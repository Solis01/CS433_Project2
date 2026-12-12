"""
Pure-PyTorch LoRA-MoE for NCSN++M (DiscriminativeModel).

Design choices (EXP04):
  - Frozen B1 backbone (27,342,350 params); default target = decoder 11 ResBlocks
    (22 x 3x3 Conv_0/Conv_1), E=4 experts, r=2, alpha=4 (scaling=2.0) -> 538,624 LoRA params (1.970%).
  - Causal single-pass shared router attached via forward hook to all_modules[14] (32x32x256):
    Statistics Pooling (mean + std with unbiased=False -> 512 dims) -> LN(512) -> Linear(512, E)
    (3,076 params) -> Total trainable = 541,700 (1.981% <= 2.0%).
  - Supports train-test consistent routing ('soft' and 'top2'), optional MLP hidden layer
    (--gate_hidden), optional shared Encoder+Bottleneck LoRA ablation (--shared_enc_rank),
    explicit gate passing (forward(x, gate)), and EXP05-ready adapter checkpoint schema:
      {config, experts, gate, ema, base_ckpt, metrics}.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sgmse.lora import (
    BOTTLENECK_RESBLOCKS,
    DECODER_ALL_RESBLOCKS,
    ENCODER_RESBLOCKS,
    LoRAConv2d,
)


# --------------------------------------------------------------- routing state
class RoutingContext:
    """Shared per-forward routing state populated by hook on all_modules[14]."""

    def __init__(self):
        self.weights: Optional[torch.Tensor] = None       # (B, E)
        self.logits: Optional[torch.Tensor] = None        # (B, E)
        self.pooled_feat: Optional[torch.Tensor] = None   # (B, 512)
        self.gate_override: Optional[torch.Tensor] = None  # optional (B, E) or (1, E)

    def clear(self):
        self.weights = None
        self.logits = None
        self.pooled_feat = None
        self.gate_override = None


# ---------------------------------------------------------------------- router
class StatisticsPoolRouter(nn.Module):
    """
    Per-utterance dynamic router operating on bottleneck feature map h_14 (B, C, H', W').

    Pooling: concat(mean(h), sqrt(var(h, unbiased=False) + eps)) -> (B, 2C = 512).
    Head:    LayerNorm(2C, affine=True) -> Linear(2C, E)  [if gate_hidden == 0]
             or LayerNorm(2C) -> Linear(2C, H) -> SiLU -> Linear(H, E).
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_experts: int = 4,
        gate_hidden: int = 0,
        routing: str = "soft",
        temperature: float = 1.0,
        noisy_gate_std: float = 0.0,
        use_ema_bias: bool = False,
        ema_bias_rate: float = 1e-3,
        eps: float = 1e-6,
    ):
        super().__init__()
        if routing not in ("soft", "top2"):
            raise ValueError(f"Unsupported routing '{routing}'. Expected 'soft' or 'top2'.")
        if num_experts < 2:
            raise ValueError(f"num_experts must be >= 2 for MoE, got {num_experts}")
        if routing == "top2" and num_experts < 2:
            raise ValueError("top2 routing requires num_experts >= 2")

        self.in_channels = int(in_channels)
        self.in_dim = 2 * self.in_channels
        self.num_experts = int(num_experts)
        self.gate_hidden = int(gate_hidden)
        self.routing = routing
        self.temperature = float(temperature)
        self.noisy_gate_std = float(noisy_gate_std)
        self.use_ema_bias = bool(use_ema_bias)
        self.ema_bias_rate = float(ema_bias_rate)
        self.eps = float(eps)

        self.norm = nn.LayerNorm(self.in_dim, elementwise_affine=True)
        if self.gate_hidden <= 0:
            self.proj = nn.Linear(self.in_dim, self.num_experts, bias=True)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.proj.bias)
        else:
            fc1 = nn.Linear(self.in_dim, self.gate_hidden, bias=True)
            fc2 = nn.Linear(self.gate_hidden, self.num_experts, bias=True)
            nn.init.kaiming_uniform_(fc1.weight, a=math.sqrt(5))
            nn.init.zeros_(fc1.bias)
            nn.init.normal_(fc2.weight, mean=0.0, std=0.01)
            nn.init.zeros_(fc2.bias)
            self.proj = nn.Sequential(fc1, nn.SiLU(), fc2)

        # Optional DeepSeek-V3 auxiliary-loss-free load-balancing bias (non-gradient)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        """Duration-invariant Statistics Pooling (mean + std, unbiased=False)."""
        mean = h.mean(dim=(2, 3))
        var = h.var(dim=(2, 3), unbiased=False)
        std = torch.sqrt(var + self.eps)
        return torch.cat([mean, std], dim=-1)

    def forward(
        self, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h: bottleneck tensor (B, C, H', W')
        Returns:
            weights: (B, E) routing weights
            logits:  (B, E) raw router logits (pre-temperature)
            feat:    (B, 2C) pooled feature vector
        """
        feat = self.pool(h)
        logits = self.proj(self.norm(feat))
        scaled = logits / max(self.temperature, 1e-6)

        if self.training and self.noisy_gate_std > 0.0:
            scaled = scaled + torch.randn_like(scaled) * self.noisy_gate_std

        if self.routing == "soft":
            eff = scaled + self.expert_bias if self.use_ema_bias else scaled
            weights = F.softmax(eff, dim=-1)
        elif self.routing == "top2":
            sel_scores = scaled + self.expert_bias if self.use_ema_bias else scaled
            topk_idx = torch.topk(sel_scores, k=2, dim=-1).indices  # (B, 2)
            # Gather un-biased scaled logits for the selected top-2 experts and softmax
            topk_logits = torch.gather(scaled, dim=-1, index=topk_idx)
            topk_w = F.softmax(topk_logits, dim=-1)
            weights = torch.zeros_like(scaled).scatter_(dim=-1, index=topk_idx, src=topk_w)
        else:
            raise RuntimeError(f"Unknown routing mode {self.routing}")

        return weights, logits, feat

    @torch.no_grad()
    def update_ema_bias(self, weights: torch.Tensor):
        """Auxiliary-loss-free bias update (nudges under-used experts upward)."""
        if not self.use_ema_bias:
            return
        usage = weights.detach().mean(dim=0)  # (E,)
        target = 1.0 / self.num_experts
        self.expert_bias.add_(self.ema_bias_rate * torch.sign(target - usage))


def compute_router_aux_losses(
    logits: torch.Tensor,
    weights: torch.Tensor,
    routing: str = "soft",
) -> Dict[str, torch.Tensor]:
    """
    Compute Switch load-balancing loss, router z-loss, and normalized entropies.

    Args:
        logits:  (B, E) raw router logits
        weights: (B, E) routing probabilities/weights
        routing: 'soft' or 'top2'
    """
    num_experts = weights.size(-1)
    probs = F.softmax(logits, dim=-1)
    p_mean = probs.mean(dim=0)  # (E,)

    if routing == "top2":
        # Fraction of utterances selecting each expert (normalized so sum(f) == 1)
        active = (weights > 0).float()
        f_e = active.mean(dim=0) / active.sum(dim=-1).mean().clamp_min(1.0)
    else:
        # Soft-routing Switch surrogate: E * sum(P_e^2) (minimized at uniform 1/E -> value 1.0)
        f_e = p_mean.detach()

    # Load-balancing loss: value == 1.0 at exact balance, up to E at full collapse.
    # Subtract 1.0 so ideal balance gives 0.0 penalty.
    bal_loss = num_experts * torch.sum(f_e * p_mean) - 1.0

    # Router z-loss (prevents logit drift / saturation)
    log_z = torch.logsumexp(logits, dim=-1)
    z_loss = torch.mean(log_z.pow(2))

    # Normalized entropies in [0, 1]
    log_e = math.log(num_experts)
    w_clamped = weights.clamp_min(1e-8)
    ent_sample = -(w_clamped * torch.log(w_clamped)).sum(dim=-1).mean() / log_e
    w_bar = weights.mean(dim=0).clamp_min(1e-8)
    ent_batch = -(w_bar * torch.log(w_bar)).sum() / log_e

    return {
        "bal_loss": bal_loss,
        "z_loss": z_loss,
        "ent_sample": ent_sample,
        "ent_batch": ent_batch,
    }


# --------------------------------------------------------------- MoE LoRA conv
class MoELoRAConv2d(nn.Module):
    """
    Vectorized multi-expert Conv2d LoRA (3x3 -> 1x1) with explicit gate interface.

    forward(x, gate=None):
      - If `gate` is explicitly passed (shape (B, E)), uses it directly.
      - Otherwise reads `self.ctx.weights` populated by the shared router hook.
      - Preserves exact zero delta at initialization (lora_B = 0) and breaks expert
        symmetry at step 1 via independent per-expert Kaiming init on lora_A.
    """

    def __init__(
        self,
        base: nn.Conv2d,
        num_experts: int = 4,
        r: int = 2,
        alpha: float = 4.0,
        dropout: float = 0.05,
        ctx: Optional[RoutingContext] = None,
    ):
        super().__init__()
        if not isinstance(base, nn.Conv2d):
            raise TypeError(f"MoELoRAConv2d expects nn.Conv2d, got {type(base).__name__}")
        if base.groups != 1:
            raise ValueError(f"MoELoRAConv2d requires groups=1, got {base.groups}")
        if r <= 0 or num_experts <= 0:
            raise ValueError(f"Invalid r={r}, num_experts={num_experts}")

        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.num_experts = int(num_experts)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.ctx = ctx

        # Single fused 3x3 conv for all E experts: weight shape (E*r, C_in, kH, kW)
        self.lora_A = nn.Conv2d(
            in_channels=base.in_channels,
            out_channels=self.num_experts * self.r,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
        )
        # Per-expert independent Kaiming uniform init (exact same fan_in = C_in * kH * kW)
        with torch.no_grad():
            for e in range(self.num_experts):
                slice_w = self.lora_A.weight[e * self.r : (e + 1) * self.r]
                nn.init.kaiming_uniform_(slice_w, a=math.sqrt(5))

        # Expert 1x1 projections initialized to exact zeros -> step 0 identical to B1
        self.lora_B = nn.Parameter(torch.zeros(self.num_experts, base.out_channels, self.r))

    def expert_delta_weights(self) -> torch.Tensor:
        """Return per-expert weight deltas of shape (E, C_out, C_in, kH, kW)."""
        a = self.lora_A.weight.view(
            self.num_experts, self.r, self.base.in_channels, *self.base.kernel_size
        )
        return torch.einsum("eor,erihw->eoihw", self.lora_B, a) * self.scaling

    def forward(self, x: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.base(x)
        g = gate if gate is not None else (self.ctx.weights if self.ctx is not None else None)
        if g is None:
            raise RuntimeError(
                "MoELoRAConv2d received no gate tensor (pass `gate` or attach RoutingContext)."
            )
        if g.ndim != 2 or g.size(1) != self.num_experts:
            raise ValueError(f"Expected gate shape (B, {self.num_experts}), got {tuple(g.shape)}")

        # Fast-path zero gate (e.g. --gate_fixed zero sanity check against B1)
        if not self.training and torch.count_nonzero(g).item() == 0:
            return out

        h = self.lora_A(self.lora_dropout(x))  # (B, E*r, H, W)
        B_sz, _, H, W = h.shape
        h = h.view(B_sz, self.num_experts, self.r, H, W)
        h = h * g.to(dtype=h.dtype, device=h.device)[:, :, None, None, None]
        delta = torch.einsum("berhw,eor->bohw", h, self.lora_B) * self.scaling
        return out + delta


# ------------------------------------------------------------ injection & I/O
def iter_moe_modules(model: nn.Module) -> List[Tuple[str, MoELoRAConv2d]]:
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, MoELoRAConv2d)
    ]


def moe_delta_norm(model: nn.Module) -> float:
    """Global Frobenius norm across all MoE expert weight deltas (and any shared LoRA)."""
    sq = 0.0
    with torch.no_grad():
        for _, mod in model.named_modules():
            if isinstance(mod, MoELoRAConv2d):
                dw = mod.expert_delta_weights()
                sq += float(dw.float().pow(2).sum().item())
            elif isinstance(mod, LoRAConv2d):
                dw = mod.delta_weight()
                sq += float(dw.float().pow(2).sum().item())
    return math.sqrt(sq)


def inject_lora_moe(
    model: nn.Module,
    num_experts: int = 4,
    r: int = 2,
    alpha: float = 4.0,
    dropout: float = 0.05,
    routing: str = "soft",
    gate_hidden: int = 0,
    temperature: float = 1.0,
    noisy_gate_std: float = 0.0,
    use_ema_bias: bool = False,
    ema_bias_rate: float = 1e-3,
    shared_enc_rank: int = 0,
    shared_enc_alpha: Optional[float] = None,
) -> Tuple[StatisticsPoolRouter, RoutingContext, Dict]:
    """
    Freeze the entire NCSN++M model, register a shared StatisticsPoolRouter hook on
    all_modules[14] (bottleneck 32x32x256), and wrap decoder 11 ResBlocks (22 x 3x3 convs)
    with MoELoRAConv2d. Optionally wraps Encoder+Bottleneck with shared single LoRAConv2d
    for ablation (`shared_enc_rank > 0`).
    """
    if not hasattr(model, "dnn") or not hasattr(model.dnn, "all_modules"):
        raise ValueError("Expected model.dnn.all_modules (NCSNpp backbone)")
    all_modules = model.dnn.all_modules
    if len(all_modules) != 34:
        raise ValueError(f"Expected 34 modules in NCSN++M backbone, got {len(all_modules)}")

    total_base_params = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False

    ctx = RoutingContext()
    router = StatisticsPoolRouter(
        in_channels=256,
        num_experts=num_experts,
        gate_hidden=gate_hidden,
        routing=routing,
        temperature=temperature,
        noisy_gate_std=noisy_gate_std,
        use_ema_bias=use_ema_bias,
        ema_bias_rate=ema_bias_rate,
    )
    # Register router as a proper submodule on model so .to(), EMA, and state_dict include it
    model.moe_router = router
    model.moe_ctx = ctx

    # Forward hook on all_modules[14] computes per-utterance gate causally before Decoder [15..31]
    def _bottleneck_hook(_module, _inp, output):
        if ctx.gate_override is not None:
            feat = router.pool(output)
            logits = router.proj(router.norm(feat))
            g = ctx.gate_override.to(dtype=output.dtype, device=output.device)
            if g.size(0) == 1 and output.size(0) > 1:
                g = g.expand(output.size(0), -1)
            ctx.weights = g
            ctx.logits = logits
            ctx.pooled_feat = feat
        else:
            weights, logits, feat = router(output)
            ctx.weights = weights
            ctx.logits = logits
            ctx.pooled_feat = feat

    model._moe_hook_handle = all_modules[14].register_forward_hook(_bottleneck_hook)

    wrapped_moe_layers: List[str] = []
    for idx in DECODER_ALL_RESBLOCKS:
        block = all_modules[idx]
        for attr in ("Conv_0", "Conv_1"):
            conv = getattr(block, attr, None)
            if not isinstance(conv, nn.Conv2d) or conv.kernel_size != (3, 3):
                raise RuntimeError(f"all_modules[{idx}].{attr} expected 3x3 Conv2d, got {conv}")
            setattr(
                block,
                attr,
                MoELoRAConv2d(
                    conv,
                    num_experts=num_experts,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                    ctx=ctx,
                ),
            )
            wrapped_moe_layers.append(f"dnn.all_modules.{idx}.{attr}")

    wrapped_shared_enc_layers: List[str] = []
    if shared_enc_rank > 0:
        enc_alpha = float(shared_enc_alpha) if shared_enc_alpha is not None else float(2 * shared_enc_rank)
        for idx in ENCODER_RESBLOCKS + BOTTLENECK_RESBLOCKS:
            block = all_modules[idx]
            for attr in ("Conv_0", "Conv_1"):
                conv = getattr(block, attr, None)
                if not isinstance(conv, nn.Conv2d) or conv.kernel_size != (3, 3):
                    raise RuntimeError(f"all_modules[{idx}].{attr} expected 3x3 Conv2d, got {conv}")
                setattr(
                    block,
                    attr,
                    LoRAConv2d(conv, r=shared_enc_rank, alpha=enc_alpha, dropout=dropout),
                )
                wrapped_shared_enc_layers.append(f"dnn.all_modules.{idx}.{attr}")

    moe_lora_params = sum(
        p.numel()
        for _, m in iter_moe_modules(model)
        for p in m.parameters()
        if p.requires_grad
    )
    shared_enc_params = sum(
        p.numel()
        for _, m in model.named_modules()
        if isinstance(m, LoRAConv2d)
        for p in m.parameters()
        if p.requires_grad
    )
    gate_params = sum(p.numel() for p in router.parameters() if p.requires_grad)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    info = {
        "target": "dec_all" if shared_enc_rank == 0 else "dec_all_plus_shared_enc",
        "num_experts": int(num_experts),
        "rank": int(r),
        "alpha": float(alpha),
        "scaling": float(alpha) / float(r),
        "dropout": float(dropout),
        "routing": routing,
        "gate_hidden": int(gate_hidden),
        "temperature": float(temperature),
        "noisy_gate_std": float(noisy_gate_std),
        "use_ema_bias": bool(use_ema_bias),
        "ema_bias_rate": float(ema_bias_rate),
        "shared_enc_rank": int(shared_enc_rank),
        "shared_enc_alpha": float(shared_enc_alpha) if shared_enc_alpha is not None else (float(2 * shared_enc_rank) if shared_enc_rank > 0 else 0.0),
        "base_params": int(total_base_params),
        "moe_lora_params": int(moe_lora_params),
        "shared_enc_params": int(shared_enc_params),
        "gate_params": int(gate_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_base_params, 4),
        "num_moe_layers": len(wrapped_moe_layers),
        "wrapped_moe_layers": wrapped_moe_layers,
        "wrapped_shared_enc_layers": wrapped_shared_enc_layers,
    }
    return router, ctx, info


def extract_moe_adapter_payload(
    model: nn.Module,
    config: Dict,
    base_ckpt: str,
    metrics: Optional[Dict] = None,
) -> Dict:
    """
    Build the standardized EXP05-ready `moe_adapter.pt` payload:
        {config, experts, gate, ema, base_ckpt, metrics}

    Assumes EMA weights have already been copied into live model parameters
    (e.g. model.eval(no_ema=False)) so `experts` and `gate` directly hold the
    best EMA-smoothed weights ready for inference or frozen EXP05 base usage.
    """
    experts: Dict[str, torch.Tensor] = {}
    gate: Dict[str, torch.Tensor] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("moe_router."):
            gate[name[len("moe_router."):]] = param.detach().cpu().clone()
        else:
            experts[name] = param.detach().cpu().clone()

    # Also persist router buffers (e.g. expert_bias)
    for name, buf in model.moe_router.named_buffers():
        gate[name] = buf.detach().cpu().clone()

    ema_meta = {}
    if hasattr(model, "ema") and model.ema is not None:
        ema_meta = {
            "decay": float(model.ema.decay),
            "num_updates": int(model.ema.num_updates) if model.ema.num_updates is not None else 0,
            "weights_are_ema_smoothed": True,
        }

    return {
        "config": config,
        "experts": experts,
        "gate": gate,
        "ema": ema_meta,
        "base_ckpt": str(base_ckpt),
        "metrics": metrics or {},
    }


def load_moe_adapter_into_model(
    model: nn.Module,
    adapter_payload: Dict,
) -> Tuple[StatisticsPoolRouter, RoutingContext, Dict]:
    """
    Inject LoRA-MoE matching `adapter_payload['config']` onto a freshly loaded
    (and B1-EMA-copied) DiscriminativeModel, and load saved `experts` & `gate` weights.
    """
    cfg = adapter_payload["config"]
    router, ctx, info = inject_lora_moe(
        model,
        num_experts=cfg["num_experts"],
        r=cfg["rank"],
        alpha=cfg["alpha"],
        dropout=cfg.get("dropout", 0.05),
        routing=cfg["routing"],
        gate_hidden=cfg.get("gate_hidden", 0),
        temperature=cfg.get("temperature", 1.0),
        noisy_gate_std=0.0,  # never add exploration noise at load/eval
        use_ema_bias=cfg.get("use_ema_bias", False),
        ema_bias_rate=cfg.get("ema_bias_rate", 1e-3),
        shared_enc_rank=cfg.get("shared_enc_rank", 0),
        shared_enc_alpha=cfg.get("shared_enc_alpha", None),
    )

    # Load router parameters & buffers strictly
    router_sd = adapter_payload["gate"]
    missing_g, unexpected_g = router.load_state_dict(router_sd, strict=True)
    if missing_g or unexpected_g:
        raise RuntimeError(f"Router load mismatch: missing={missing_g}, unexpected={unexpected_g}")

    # Load expert parameters strictly
    experts_sd = adapter_payload["experts"]
    param_map = dict(model.named_parameters())
    missing_e = [
        n for n, p in param_map.items()
        if p.requires_grad and not n.startswith("moe_router.") and n not in experts_sd
    ]
    unexpected_e = [n for n in experts_sd if n not in param_map]
    if missing_e or unexpected_e:
        raise RuntimeError(f"Experts load mismatch: missing={missing_e[:5]}, unexpected={unexpected_e[:5]}")

    with torch.no_grad():
        for name, tensor in experts_sd.items():
            param_map[name].copy_(tensor.to(device=param_map[name].device, dtype=param_map[name].dtype))

    # Both B1 base (after ema.copy_to) and saved moe_adapter.pt already hold EMA-smoothed
    # weights. Clear stale B1 EMA (which had 267 params and possibly non-None collected_params
    # from B1 checkpoint) so ScoreModel.train()/eval() never attempts a mismatched restore.
    if hasattr(model, "ema") and model.ema is not None:
        model.ema.collected_params = None
    model._error_loading_ema = True

    return router, ctx, info


# -------------------------------------------------------- routing diagnostics
def _discrete_nmi(labels_a: List, labels_b: List) -> float:
    """Normalized Mutual Information I(A; B) / sqrt(H(A) * H(B)) in [0, 1]."""
    n = len(labels_a)
    if n == 0:
        return float("nan")
    a_vals = sorted(set(labels_a))
    b_vals = sorted(set(labels_b))
    a_idx = {v: i for i, v in enumerate(a_vals)}
    b_idx = {v: i for i, v in enumerate(b_vals)}
    joint = np.zeros((len(a_vals), len(b_vals)), dtype=np.float64)
    for va, vb in zip(labels_a, labels_b):
        joint[a_idx[va], b_idx[vb]] += 1.0
    joint /= n
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    mi = float(np.sum(joint[mask] * np.log(joint[mask] / (pa @ pb)[mask])))
    ha = float(-np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
    hb = float(-np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
    if ha <= 1e-12 or hb <= 1e-12:
        return 0.0
    return mi / math.sqrt(ha * hb)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(xm, ym) / denom)


def compute_routing_diagnostics(
    weights: np.ndarray,
    noise_labels: Optional[List[str]] = None,
    snr_values: Optional[List[float]] = None,
    durations_s: Optional[List[float]] = None,
) -> Dict:
    """
    Compute collapse & interpretability diagnostics on routing weights (N, E).
    Includes duration correlation check to catch unintended length-based routing.
    """
    w = np.asarray(weights, dtype=np.float64)
    n, E = w.shape
    log_e = math.log(E)

    top1 = np.argmax(w, axis=1)
    hard_usage = [float(np.mean(top1 == e)) for e in range(E)]
    soft_usage = [float(np.mean(w[:, e])) for e in range(E)]
    weight_std = [float(np.std(w[:, e])) for e in range(E)]

    wc = np.clip(w, 1e-12, 1.0)
    ent_sample = float(np.mean(-np.sum(wc * np.log(wc), axis=1)) / log_e)
    w_bar = np.clip(w.mean(axis=0), 1e-12, 1.0)
    ent_batch = float(-np.sum(w_bar * np.log(w_bar)) / log_e)

    out = {
        "n_samples": int(n),
        "hard_usage": hard_usage,
        "soft_usage": soft_usage,
        "usage_min": float(min(hard_usage)),
        "usage_max": float(max(hard_usage)),
        "weight_std": weight_std,
        "norm_entropy_sample": ent_sample,
        "norm_entropy_batch": ent_batch,
    }

    if noise_labels is not None and len(noise_labels) == n:
        out["nmi_noise"] = _discrete_nmi(top1.tolist(), list(noise_labels))

    if snr_values is not None and len(snr_values) == n:
        snr_arr = np.asarray(snr_values, dtype=np.float64)
        out["nmi_snr"] = _discrete_nmi(top1.tolist(), [f"{s:g}" for s in snr_values])
        out["corr_snr"] = [_pearson_corr(w[:, e], snr_arr) for e in range(E)]
        out["max_abs_corr_snr"] = float(max(abs(c) for c in out["corr_snr"]))

    if durations_s is not None and len(durations_s) == n:
        dur_arr = np.asarray(durations_s, dtype=np.float64)
        out["corr_duration"] = [_pearson_corr(w[:, e], dur_arr) for e in range(E)]
        out["max_abs_corr_duration"] = float(max(abs(c) for c in out["corr_duration"]))

    return out
