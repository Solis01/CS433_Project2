"""
Additive LoRA composition utilities (EXP05 S1 baseline & general task arithmetic).

Supports applying a saved EXP03 `lora_adapter.pt` onto either:
  - a vanilla DiscriminativeModel (plain nn.Conv2d / NIN modules), OR
  - a LoRA-MoE DiscriminativeModel (adds beta * dW directly into MoELoRAConv2d.base.weight
    so forward computes (W0 + beta * dW_ext) + dW_MoE(g(x)) with zero runtime overhead).
"""

import math
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn as nn

from sgmse.lora import LoRAConv2d, LoRANIN
from sgmse.lora_moe import MoELoRAConv2d


def _resolve_module(root: nn.Module, dotted_name: str) -> nn.Module:
    mod = root
    for part in dotted_name.split("."):
        mod = getattr(mod, part)
    return mod


@torch.no_grad()
def add_lora_delta(
    model: nn.Module,
    adapter_path: Union[str, Path],
    beta: float = 1.0,
) -> Dict:
    """
    Add `beta * dW_adapter` from a saved `lora_adapter.pt` into `model` weights in-place.

    Mathematical effect:
        W_target <- W_target + beta * (alpha / r) * (B @ A)

    Args:
        model:        DiscriminativeModel (plain or LoRA-MoE wrapped)
        adapter_path: path to EXP03 `lora_adapter.pt`
        beta:         scalar multiplier for the added LoRA delta (0.0 = no-op)

    Returns:
        Summary dict with layer counts, Frobenius norm of applied delta, and
        whether Encoder/Bottleneck layers (idx <= 14) were modified.
    """
    payload = torch.load(str(adapter_path), map_location="cpu")
    if "adapter_state_dict" not in payload or "lora_config" not in payload:
        raise ValueError(f"{adapter_path} is not a valid EXP03 lora_adapter.pt file")

    sd: Dict[str, torch.Tensor] = payload["adapter_state_dict"]
    cfg: Dict = payload["lora_config"]
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    scaling = (alpha / rank) * float(beta)

    # Group LoRA A/B pairs by layer prefix
    conv_prefixes = sorted(
        k[: -len(".lora_A.weight")]
        for k in sd
        if k.endswith(".lora_A.weight")
    )
    nin_prefixes = sorted(
        k[: -len(".lora_A")]
        for k in sd
        if k.endswith(".lora_A")
    )

    sq_norm = 0.0
    applied_layers = []
    encoder_modified = False

    for prefix in conv_prefixes:
        a = sd[f"{prefix}.lora_A.weight"].float()                       # (r, C_in, kH, kW)
        b = sd[f"{prefix}.lora_B.weight"].float().squeeze(-1).squeeze(-1)  # (C_out, r)
        dw = torch.einsum("or,rihw->oihw", b, a) * scaling

        target = _resolve_module(model, prefix)
        if isinstance(target, (MoELoRAConv2d, LoRAConv2d)):
            base_conv = target.base
        elif isinstance(target, nn.Conv2d):
            base_conv = target
        else:
            raise TypeError(f"Unsupported target at {prefix}: {type(target).__name__}")

        if base_conv.weight.shape != dw.shape:
            raise RuntimeError(
                f"Shape mismatch at {prefix}: model={tuple(base_conv.weight.shape)} vs delta={tuple(dw.shape)}"
            )
        base_conv.weight.data.add_(dw.to(dtype=base_conv.weight.dtype, device=base_conv.weight.device))
        sq_norm += float(dw.pow(2).sum().item())
        applied_layers.append(prefix)

        # Check if module belongs to Encoder/Bottleneck (all_modules[0..14])
        parts = prefix.split(".")
        if len(parts) >= 3 and parts[1] == "all_modules" and parts[2].isdigit():
            if int(parts[2]) <= 14:
                encoder_modified = True

    for prefix in nin_prefixes:
        a = sd[f"{prefix}.lora_A"].float()  # (in_dim, r)
        b = sd[f"{prefix}.lora_B"].float()  # (r, out_dim)
        dw = (a @ b) * scaling

        target = _resolve_module(model, prefix)
        if isinstance(target, LoRANIN):
            base_nin = target.base
        elif hasattr(target, "W"):
            base_nin = target
        else:
            raise TypeError(f"Unsupported NIN target at {prefix}: {type(target).__name__}")

        if base_nin.W.shape != dw.shape:
            raise RuntimeError(
                f"Shape mismatch at {prefix}: model={tuple(base_nin.W.shape)} vs delta={tuple(dw.shape)}"
            )
        base_nin.W.data.add_(dw.to(dtype=base_nin.W.dtype, device=base_nin.W.device))
        sq_norm += float(dw.pow(2).sum().item())
        applied_layers.append(prefix)
        encoder_modified = True

    return {
        "adapter_path": str(adapter_path),
        "beta": float(beta),
        "rank": rank,
        "alpha": alpha,
        "num_layers_applied": len(applied_layers),
        "applied_delta_norm": math.sqrt(sq_norm),
        "encoder_modified": encoder_modified,
    }
