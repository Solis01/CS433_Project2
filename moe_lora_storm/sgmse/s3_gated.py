"""
EXP 05 - S3-Gated Unified Composition Module (VBD-MoE x Pathology Residual LoRA).

Orthogonally decouples background noise adaptation (frozen VBD-MoE softmax router)
and pathological voice adaptation (pathology residual LoRA gated by a 1D sigmoid
domain gate), both reading the same frozen B1 bottleneck representation h_14:

    y = W_B1 x + sum_e g_e(h_14) dW_e^VBD x + gamma(h_14) dW^path x

Key guarantees:
  - Frozen B1 Encoder + Bottleneck (all_modules[0..14]) -> zero router covariate shift.
  - gamma = 0.0 -> bit-for-bit identical to frozen VBD-MoE (0.000 dB forgetting on healthy speech).
  - Step-0 path_B = 0 -> starts identically from the frozen VBD-MoE strong multi-noise prior.
  - Zero edits to any existing EXP01-04 file.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from sgmse.lora import DECODER_ALL_RESBLOCKS
from sgmse.lora_moe import MoELoRAConv2d


class DomainContext:
    """Shared per-forward state for the 1D pathology domain gate gamma in [0, 1]."""

    def __init__(self):
        self.gamma: Optional[torch.Tensor] = None           # (B, 1)
        self.logit: Optional[torch.Tensor] = None           # (B, 1)
        self.gamma_override: Optional[torch.Tensor] = None  # optional (B, 1) or (1, 1)

    def clear(self):
        self.gamma = None
        self.logit = None
        self.gamma_override = None


class DomainGate(nn.Module):
    """
    Lightweight 1D sigmoid pathology domain gate reading frozen h_14 (B, 256, H', W'):
        Statistics Pooling (mean + std, unbiased=False) -> LN(512) -> Linear(512, 1) -> Sigmoid
    Total parameters: 1,024 + 513 = 1,537.
    """

    def __init__(self, in_channels: int = 256, eps: float = 1e-6):
        super().__init__()
        self.in_channels = int(in_channels)
        self.in_dim = 2 * self.in_channels
        self.eps = float(eps)
        self.norm = nn.LayerNorm(self.in_dim, elementwise_affine=True)
        self.fc = nn.Linear(self.in_dim, 1, bias=True)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def pool(self, h: torch.Tensor) -> torch.Tensor:
        mean = h.mean(dim=(2, 3))
        var = h.var(dim=(2, 3), unbiased=False)
        std = torch.sqrt(var + self.eps)
        return torch.cat([mean, std], dim=-1)

    def forward_from_pooled(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logit = self.fc(self.norm(feat))
        gamma = torch.sigmoid(logit)
        return gamma, logit

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_from_pooled(self.pool(h))


class PathologyResidualConv2d(nn.Module):
    """
    Wraps a frozen MoELoRAConv2d and adds a gamma-gated pathology residual Conv-LoRA:
        out = moe_layer(x, gate=gate) + gamma * scaling * path_B(path_A(dropout(x)))
    """

    def __init__(
        self,
        moe_layer: MoELoRAConv2d,
        r: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
        domain_ctx: Optional[DomainContext] = None,
    ):
        super().__init__()
        if not isinstance(moe_layer, MoELoRAConv2d):
            raise TypeError(f"Expected MoELoRAConv2d, got {type(moe_layer).__name__}")
        if r <= 0:
            raise ValueError(f"rank must be > 0, got {r}")

        self.moe_layer = moe_layer
        for p in self.moe_layer.parameters():
            p.requires_grad = False

        base = moe_layer.base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.path_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.domain_ctx = domain_ctx

        self.path_A = nn.Conv2d(
            in_channels=base.in_channels,
            out_channels=self.r,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
        )
        self.path_B = nn.Conv2d(
            in_channels=self.r,
            out_channels=base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.path_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.path_B.weight)

    def delta_weight(self) -> torch.Tensor:
        b = self.path_B.weight.squeeze(-1).squeeze(-1)  # (C_out, r)
        return torch.einsum("or,rihw->oihw", b, self.path_A.weight) * self.scaling

    def forward(
        self,
        x: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
        gamma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.moe_layer(x, gate=gate)
        gam = gamma if gamma is not None else (self.domain_ctx.gamma if self.domain_ctx is not None else None)

        if gam is None:
            # Default: active with gamma = 1.0 (e.g., Step 1 pathology training)
            delta = self.path_B(self.path_A(self.path_dropout(x))) * self.scaling
            return out + delta

        if not self.training and torch.count_nonzero(gam).item() == 0:
            return out

        delta = self.path_B(self.path_A(self.path_dropout(x))) * self.scaling
        return out + delta * gam.to(dtype=delta.dtype, device=delta.device)[:, :, None, None]


def iter_path_residual_modules(model: nn.Module) -> List[Tuple[str, PathologyResidualConv2d]]:
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, PathologyResidualConv2d)
    ]


def path_delta_norm(model: nn.Module) -> float:
    sq = 0.0
    with torch.no_grad():
        for _, mod in iter_path_residual_modules(model):
            dw = mod.delta_weight()
            sq += float(dw.float().pow(2).sum().item())
    return math.sqrt(sq)


def attach_s3_gated(
    model: nn.Module,
    r: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
    train_domain_gate: bool = False,
) -> Tuple[DomainGate, DomainContext, Dict]:
    """
    Freeze B1 + VBD-MoE completely, attach a DomainGate hook on all_modules[14],
    and wrap all 22 decoder MoELoRAConv2d layers with PathologyResidualConv2d.

    By default (`train_domain_gate=False`), ONLY the 22 PathologyResidualConv2d
    modules have requires_grad=True (ready for Step 1 training).
    """
    if not hasattr(model, "moe_router") or not hasattr(model, "moe_ctx"):
        raise RuntimeError("Model must have VBD-MoE loaded before calling attach_s3_gated().")

    # Freeze entire B1 + VBD-MoE base
    for p in model.parameters():
        p.requires_grad = False

    domain_ctx = DomainContext()
    domain_gate = DomainGate(in_channels=256)
    for p in domain_gate.parameters():
        p.requires_grad = bool(train_domain_gate)

    model.domain_gate = domain_gate
    model.domain_ctx = domain_ctx

    def _domain_hook(_module, _inp, output):
        if domain_ctx.gamma_override is not None:
            g_ov = domain_ctx.gamma_override.to(dtype=output.dtype, device=output.device)
            if g_ov.ndim == 1:
                g_ov = g_ov.unsqueeze(-1)
            if g_ov.size(0) == 1 and output.size(0) > 1:
                g_ov = g_ov.expand(output.size(0), -1)
            gamma_auto, logit = domain_gate(output)
            domain_ctx.gamma = g_ov
            domain_ctx.logit = logit
        else:
            gamma, logit = domain_gate(output)
            domain_ctx.gamma = gamma
            domain_ctx.logit = logit

    model._domain_hook_handle = model.dnn.all_modules[14].register_forward_hook(_domain_hook)

    all_modules = model.dnn.all_modules
    wrapped_layers: List[str] = []
    for idx in DECODER_ALL_RESBLOCKS:
        block = all_modules[idx]
        for attr in ("Conv_0", "Conv_1"):
            moe_conv = getattr(block, attr, None)
            if not isinstance(moe_conv, MoELoRAConv2d):
                raise RuntimeError(
                    f"Expected MoELoRAConv2d at all_modules[{idx}].{attr}, got {type(moe_conv).__name__}"
                )
            setattr(
                block,
                attr,
                PathologyResidualConv2d(
                    moe_conv,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                    domain_ctx=domain_ctx,
                ),
            )
            wrapped_layers.append(f"dnn.all_modules.{idx}.{attr}")

    path_params = sum(
        p.numel()
        for _, m in iter_path_residual_modules(model)
        for p in (m.path_A.weight, m.path_B.weight)
    )
    domain_gate_params = sum(p.numel() for p in domain_gate.parameters())
    moe_params = sum(
        p.numel()
        for _, m in model.named_modules()
        if isinstance(m, MoELoRAConv2d)
        for p in (m.lora_A.weight, m.lora_B)
    )
    router_params = sum(p.numel() for p in model.moe_router.parameters())
    base_params = 27_342_350
    total_adapter_params = moe_params + router_params + path_params + domain_gate_params

    info = {
        "path_rank": int(r),
        "path_alpha": float(alpha),
        "path_scaling": float(alpha) / float(r),
        "path_dropout": float(dropout),
        "num_path_layers": len(wrapped_layers),
        "wrapped_path_layers": wrapped_layers,
        "path_params": int(path_params),
        "domain_gate_params": int(domain_gate_params),
        "vbd_moe_params": int(moe_params + router_params),
        "total_unified_adapter_params": int(total_adapter_params),
        "total_unified_pct": round(100.0 * total_adapter_params / base_params, 4),
    }
    return domain_gate, domain_ctx, info


def extract_path_residual_payload(
    model: nn.Module,
    config: Dict,
    base_ckpt: str,
    moe_adapter_path: str,
    metrics: Optional[Dict] = None,
) -> Dict:
    """Save only the EMA-smoothed pathology residual weights (~1 MB)."""
    state = {}
    for name, mod in iter_path_residual_modules(model):
        state[f"{name}.path_A.weight"] = mod.path_A.weight.detach().cpu().clone()
        state[f"{name}.path_B.weight"] = mod.path_B.weight.detach().cpu().clone()
    return {
        "config": config,
        "state_dict": state,
        "base_ckpt": str(base_ckpt),
        "moe_adapter": str(moe_adapter_path),
        "metrics": metrics or {},
    }


def load_path_residual_into_model(model: nn.Module, payload: Dict):
    sd = payload["state_dict"]
    param_map = dict(model.named_parameters())
    missing = [k for k in sd if k not in param_map]
    if missing:
        raise RuntimeError(f"Missing pathology residual keys in model: {missing[:5]}")
    with torch.no_grad():
        for k, v in sd.items():
            param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))


def extract_domain_gate_payload(
    domain_gate: DomainGate,
    metrics: Optional[Dict] = None,
) -> Dict:
    return {
        "in_channels": domain_gate.in_channels,
        "eps": domain_gate.eps,
        "state_dict": {k: v.detach().cpu().clone() for k, v in domain_gate.state_dict().items()},
        "metrics": metrics or {},
    }


def load_domain_gate_into_model(model: nn.Module, payload: Dict):
    model.domain_gate.load_state_dict(payload["state_dict"], strict=True)
