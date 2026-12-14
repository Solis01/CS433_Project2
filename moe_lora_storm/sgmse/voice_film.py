"""
EXP 07 - Voice-Conditioned PEFT (LoRA + Zero-Initialized WavLM-FiLM) for NCSN++M.

Injects utterance-level vocal quality / pathology conditioning extracted from frozen
WavLM-Base early-to-mid acoustic layers (layers 1..6) into NCSN++M ResBlocks via
non-invasive forward hooks (ZERO edits to sgmse/backbones/ncsnpp.py or EXP01-06 files):

    h'_l = (1 + gamma_l(z_voice)) * h_l + beta_l(z_voice)

Key guarantees:
  - Zero-initialized FiLM projections (bias=False, weight=0) -> Step-0 output is
    bit-for-bit identical (0.000e+00) to the base model.
  - Passing cond_mask=0 (or z_voice=0) cleanly disables FiLM even after training
    (gamma=0, beta=0 -> exact fallback to LoRA-only output).
  - Supports both Blind Conditioning (noisy utterance WavLM features) and Clinical
    Personalized Enrollment (2-3s clean reference sentence from the same patient).
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from sgmse.lora import (
    BOTTLENECK_RESBLOCKS,
    DECODER_ALL_RESBLOCKS,
    ENCODER_RESBLOCKS,
    LoRAConv2d,
    inject_lora,
)

FILM_TARGETS: Dict[str, List[int]] = {
    "dec_all": list(DECODER_ALL_RESBLOCKS),
    "all_resblocks": list(ENCODER_RESBLOCKS) + list(BOTTLENECK_RESBLOCKS) + list(DECODER_ALL_RESBLOCKS),
}


class VoiceConditionContext:
    """Shared per-forward state holding the projected voice embedding z_voice (B, z_dim)."""

    def __init__(self):
        self.z_voice: Optional[torch.Tensor] = None

    def clear(self):
        self.z_voice = None


class WavLMVoiceProjector(nn.Module):
    """
    Projects frozen WavLM-Base multi-layer utterance statistics (B, L=6, 1536)
    into a compact voice conditioning embedding z_voice (B, z_dim=32).

    When `cond_mask` is 0 for a sample (e.g., dropout during training or zero_cond
    control at eval), z_voice for that sample is strictly zeroed out.
    """

    def __init__(
        self,
        num_layers: int = 6,
        in_dim: int = 1536,
        z_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.in_dim = int(in_dim)
        self.z_dim = int(z_dim)

        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))
        self.in_norm = nn.LayerNorm(self.in_dim, elementwise_affine=True)
        self.fc = nn.Linear(self.in_dim, self.z_dim, bias=True)
        self.act = nn.SiLU()
        self.out_norm = nn.LayerNorm(self.z_dim, elementwise_affine=True)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(
        self,
        ssl_stats: torch.Tensor,
        cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            ssl_stats: (B, L, 1536) pooled [mean, std] from frozen WavLM layers 1..L.
            cond_mask: optional (B, 1) or (B,) binary mask (1=active, 0=disabled).
        Returns:
            z_voice: (B, z_dim)
        """
        if ssl_stats.ndim != 3 or ssl_stats.size(1) != self.num_layers or ssl_stats.size(2) != self.in_dim:
            raise ValueError(
                f"Expected ssl_stats shape (B, {self.num_layers}, {self.in_dim}), got {tuple(ssl_stats.shape)}"
            )
        w = self.layer_weights().to(dtype=ssl_stats.dtype, device=ssl_stats.device)
        pooled = torch.einsum("l,bld->bd", w, ssl_stats)
        z = self.drop(self.out_norm(self.act(self.fc(self.in_norm(pooled)))))

        if cond_mask is not None:
            m = cond_mask.to(dtype=z.dtype, device=z.device)
            if m.ndim == 1:
                m = m.unsqueeze(-1)
            z = z * m
        return z


class ResBlockFiLMHead(nn.Module):
    """
    Zero-initialized bias-free linear FiLM projector for one ResBlock output (B, C, H, W):
        gamma, beta = split(W @ z_voice)
        out = h * (1 + gamma) + beta
    Bias-free + zero-init guarantees exact identity at step 0 AND whenever z_voice == 0.
    """

    def __init__(self, z_dim: int, channels: int):
        super().__init__()
        self.z_dim = int(z_dim)
        self.channels = int(channels)
        self.fc = nn.Linear(self.z_dim, 2 * self.channels, bias=False)
        nn.init.zeros_(self.fc.weight)

    def forward(self, h: torch.Tensor, z_voice: Optional[torch.Tensor]) -> torch.Tensor:
        if z_voice is None:
            return h
        gb = self.fc(z_voice.to(dtype=h.dtype, device=h.device))  # (B, 2*C)
        gamma, beta = gb.chunk(2, dim=-1)
        return h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


def _get_block_out_channels(block: nn.Module) -> int:
    conv1 = getattr(block, "Conv_1", None)
    if conv1 is None:
        raise RuntimeError(f"Expected block with Conv_1, got {type(block).__name__}")
    if isinstance(conv1, LoRAConv2d):
        return int(conv1.base.out_channels)
    if isinstance(conv1, nn.Conv2d):
        return int(conv1.out_channels)
    raise RuntimeError(f"Unsupported Conv_1 type: {type(conv1).__name__}")


def film_weight_norm(model: nn.Module) -> float:
    if not hasattr(model, "film_heads"):
        return 0.0
    sq = 0.0
    with torch.no_grad():
        for head in model.film_heads.values():
            sq += float(head.fc.weight.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def attach_voice_film(
    model: nn.Module,
    lora_target: str = "all_resblocks",
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.05,
    film_target: str = "all_resblocks",
    num_ssl_layers: int = 6,
    ssl_in_dim: int = 1536,
    z_dim: int = 32,
    proj_dropout: float = 0.1,
) -> Tuple[WavLMVoiceProjector, VoiceConditionContext, Dict]:
    """
    Freeze B1, inject LoRA adapters (via existing sgmse.lora.inject_lora), and attach
    zero-initialized FiLM modulation hooks onto all target ResBlocks.
    """
    if film_target not in FILM_TARGETS:
        raise ValueError(f"Unknown film_target '{film_target}'. Choose from {sorted(FILM_TARGETS)}")

    # 1) Freeze B1 and inject LoRA (already freezes all non-LoRA params)
    lora_info = inject_lora(
        model,
        preset=lora_target,
        r=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
    )

    # 2) Build VoiceProjector & per-block FiLM heads
    voice_ctx = VoiceConditionContext()
    voice_proj = WavLMVoiceProjector(
        num_layers=num_ssl_layers,
        in_dim=ssl_in_dim,
        z_dim=z_dim,
        dropout=proj_dropout,
    )
    film_heads = nn.ModuleDict()
    hook_handles = []

    all_modules = model.dnn.all_modules
    block_indices = FILM_TARGETS[film_target]
    for idx in block_indices:
        blk = all_modules[idx]
        ch = _get_block_out_channels(blk)
        key = f"block_{idx}"
        head = ResBlockFiLMHead(z_dim=z_dim, channels=ch)
        film_heads[key] = head

        def _make_hook(film_head: ResBlockFiLMHead):
            def _hook(_module, _inp, output):
                if voice_ctx.z_voice is None:
                    return output
                return film_head(output, voice_ctx.z_voice)
            return _hook

        hook_handles.append(blk.register_forward_hook(_make_hook(head)))

    model.voice_ctx = voice_ctx
    model.voice_projector = voice_proj
    model.film_heads = film_heads
    model._film_hook_handles = hook_handles

    proj_params = sum(p.numel() for p in voice_proj.parameters())
    film_params = sum(p.numel() for p in film_heads.parameters())
    lora_params = int(lora_info["trainable_params"])
    base_params = int(lora_info["base_params"])
    total_trainable = lora_params + proj_params + film_params

    info = {
        "lora_target": lora_target,
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "film_target": film_target,
        "film_block_indices": list(block_indices),
        "num_ssl_layers": int(num_ssl_layers),
        "ssl_in_dim": int(ssl_in_dim),
        "z_dim": int(z_dim),
        "proj_dropout": float(proj_dropout),
        "base_params": base_params,
        "lora_params": lora_params,
        "voice_projector_params": int(proj_params),
        "film_head_params": int(film_params),
        "total_trainable_params": int(total_trainable),
        "total_trainable_pct": round(100.0 * total_trainable / base_params, 4),
    }
    return voice_proj, voice_ctx, info


def extract_exp07_adapter_payload(
    model: nn.Module,
    config: Dict,
    base_ckpt: str,
    metrics: Optional[Dict] = None,
) -> Dict:
    """Save only trainable LoRA + VoiceProjector + FiLM heads (~3 MB)."""
    state = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            state[name] = p.detach().cpu().clone()
    return {
        "config": config,
        "state_dict": state,
        "base_ckpt": str(base_ckpt),
        "metrics": metrics or {},
    }


def load_exp07_adapter_into_model(model: nn.Module, payload: Dict) -> Tuple[WavLMVoiceProjector, VoiceConditionContext, Dict]:
    """Attach EXP07 LoRA + Voice-FiLM onto a clean B1 model and copy saved EMA weights."""
    cfg = payload["config"]
    voice_proj, voice_ctx, info = attach_voice_film(
        model,
        lora_target=cfg["lora_target"],
        lora_rank=int(cfg["lora_rank"]),
        lora_alpha=float(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        film_target=cfg["film_target"],
        num_ssl_layers=int(cfg["num_ssl_layers"]),
        ssl_in_dim=int(cfg["ssl_in_dim"]),
        z_dim=int(cfg["z_dim"]),
        proj_dropout=float(cfg.get("proj_dropout", 0.1)),
    )
    sd = payload["state_dict"]
    param_map = dict(model.named_parameters())
    missing = [k for k in sd if k not in param_map]
    if missing:
        raise RuntimeError(f"Missing EXP07 adapter keys in model: {missing[:5]}")
    with torch.no_grad():
        for k, v in sd.items():
            param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))

    # Avoid stale B1 EMA collected_params mismatch on eval(no_ema=True)
    if hasattr(model, "ema") and model.ema is not None:
        model.ema.collected_params = None
    model._error_loading_ema = True
    return voice_proj, voice_ctx, info
