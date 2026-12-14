"""
Pure-PyTorch LoRA adapters for NCSN++M (DiscriminativeModel).

Supports:
  - LoRAConv2d: standard unfolded Conv2d LoRA (3x3 -> 1x1) with exact merge.
  - LoRANIN:    low-rank adapter for NCSN++M's NIN (1x1 channel projection in AttnBlockpp).
  - Named placement presets tailored to the 34-module NCSN++M backbone
    (nf=128, ch_mult=(1,2,2,2), num_res_blocks=1, discriminative=True).
  - Lightweight adapter extraction (for storage / future MoE-LoRA composition)
    and lossless in-place merge back into standard nn.Conv2d / NIN modules.
"""

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------- presets
# Verified against checkpoints/wsj0_chime3_ncsnppm.ckpt (len(dnn.all_modules) == 34):
#   0      GaussianFourierProjection (128, non-trainable)
#   1      input conv3x3(2 -> 128)
#   2,3    Encoder L0 ResBlocks (3 is down=True)   |  4  Combine(2 -> 128)
#   5,6    Encoder L1 ResBlocks (6 is down=True)   |  7  Combine(2 -> 256)
#   8,9    Encoder L2 ResBlocks (9 is down=True)   | 10  Combine(2 -> 256)
#   11     Encoder L3 ResBlock
#   12,14  Bottleneck ResBlocks                    | 13  Bottleneck AttnBlockpp (4x NIN)
#   15,16  Decoder L3 ResBlocks | 17 GN | 18 prog conv3x3(256->2) | 19 ResBlock(up=True)
#   20,21  Decoder L2 ResBlocks | 22 GN | 23 prog conv3x3(256->2) | 24 ResBlock(up=True)
#   25,26  Decoder L1 ResBlocks | 27 GN | 28 prog conv3x3(256->2) | 29 ResBlock(up=True)
#   30,31  Decoder L0 ResBlocks | 32 GN | 33 prog conv3x3(128->2)
#   output_layer: Conv2d(2, 2, 1)

ENCODER_RESBLOCKS = [2, 3, 5, 6, 8, 9, 11]
BOTTLENECK_RESBLOCKS = [12, 14]
BOTTLENECK_ATTN = [13]
DECODER_LOW_RESBLOCKS = [15, 16, 19, 20, 21, 24]
DECODER_HIGH_RESBLOCKS = [25, 26, 29, 30, 31]
DECODER_HIGH_NOUP_RESBLOCKS = [25, 26, 30, 31]
DECODER_ALL_RESBLOCKS = DECODER_LOW_RESBLOCKS + DECODER_HIGH_RESBLOCKS  # 11 blocks = 22 conv3x3
PROG_HEAD_INDICES = [18, 23, 28, 33]
INPUT_IO_INDICES = [1, 4, 7, 10]

LORA_PRESETS: Dict[str, Dict] = {
    # A: negative control (4x NIN in bottleneck AttnBlockpp, 8,192 params @ r=4)
    "attn_only": {
        "conv_blocks": [],
        "nin_blocks": BOTTLENECK_ATTN,
        "unfreeze_heads": False,
        "unfreeze_io": False,
    },
    # C (without up block 29): 8x conv3x3 (89,088 params @ r=4)
    "dec_high_noup": {
        "conv_blocks": DECODER_HIGH_NOUP_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": False,
        "unfreeze_io": False,
    },
    # C: high-res decoder L1+L0 incl. up block 29 (10x conv3x3, 109,568 params @ r=4)
    "dec_high": {
        "conv_blocks": DECODER_HIGH_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": False,
        "unfreeze_io": False,
    },
    # B (Primary EXP03): all 11 decoder ResBlocks Conv_0/Conv_1 (22x conv3x3, 269,312 params @ r=4)
    "dec_all": {
        "conv_blocks": DECODER_ALL_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": False,
        "unfreeze_io": False,
    },
    # E: Primary B + unfrozen progressive output heads & output_layer (+16,142 -> 285,454 @ r=4)
    "dec_all_heads": {
        "conv_blocks": DECODER_ALL_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": True,
        "unfreeze_io": False,
    },
    # E+: Primary B + unfrozen progressive output heads + input/Combine I/O (+20,494 -> 289,806 @ r=4)
    "dec_all_io": {
        "conv_blocks": DECODER_ALL_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": True,
        "unfreeze_io": True,
    },
    # D: all 20 ResBlocks (encoder + bottleneck + decoder, 40x conv3x3, 428,544 params @ r=4)
    "all_resblocks": {
        "conv_blocks": ENCODER_RESBLOCKS + BOTTLENECK_RESBLOCKS + DECODER_ALL_RESBLOCKS,
        "nin_blocks": [],
        "unfreeze_heads": False,
        "unfreeze_io": False,
    },
    # F: non-LoRA minimal baseline (unfrozen input/Combine/output heads only, 20,494 params)
    "heads_only": {
        "conv_blocks": [],
        "nin_blocks": [],
        "unfreeze_heads": True,
        "unfreeze_io": True,
    },
}


# -------------------------------------------------------------- adapter layers
class LoRAConv2d(nn.Module):
    """
    Standard unfolded Conv2d LoRA (k x k -> 1 x 1):
        y = base(x) + scaling * lora_B(lora_A(dropout(x)))

    Mathematically equivalent to low-rank update dW = (B @ A).reshape(C_out, C_in, kH, kW)
    and merges losslessly into base.weight.
    """

    def __init__(
        self,
        base: nn.Conv2d,
        r: int = 4,
        alpha: float = 4.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if not isinstance(base, nn.Conv2d):
            raise TypeError(f"LoRAConv2d expects nn.Conv2d, got {type(base).__name__}")
        if base.groups != 1:
            raise ValueError(f"LoRAConv2d requires groups=1, got groups={base.groups}")
        if r <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {r}")

        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Conv2d(
            in_channels=base.in_channels,
            out_channels=self.r,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
        )
        self.lora_B = nn.Conv2d(
            in_channels=self.r,
            out_channels=base.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        # Standard LoRA init: Kaiming uniform on A, exact zeros on B -> dW = 0 at step 0
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def delta_weight(self) -> torch.Tensor:
        """Compute exact merged weight delta of shape (C_out, C_in, kH, kW)."""
        b = self.lora_B.weight.squeeze(-1).squeeze(-1)  # (C_out, r)
        return torch.einsum("or,rihw->oihw", b, self.lora_A.weight) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_B(self.lora_A(self.lora_dropout(x)))
        return out + delta * self.scaling

    @torch.no_grad()
    def merged_module(self) -> nn.Conv2d:
        """Fold LoRA update into self.base and return the plain nn.Conv2d."""
        dw = self.delta_weight().to(dtype=self.base.weight.dtype, device=self.base.weight.device)
        self.base.weight.data.add_(dw)
        return self.base


class LoRANIN(nn.Module):
    """
    LoRA adapter for NCSN++'s NIN layer (channel projection with W of shape (in_dim, out_dim)).
    """

    def __init__(
        self,
        base: nn.Module,
        r: int = 4,
        alpha: float = 4.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if not (hasattr(base, "W") and hasattr(base, "b") and base.W.ndim == 2):
            raise TypeError(f"LoRANIN expects an NCSN++ NIN module, got {type(base).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {r}")

        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        in_dim, out_dim = base.W.shape
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Shape (in_dim, r) and (r, out_dim) to match NIN.W's (in_dim, out_dim) layout
        self.lora_A = nn.Parameter(torch.empty(in_dim, self.r))
        self.lora_B = nn.Parameter(torch.zeros(self.r, out_dim))

        # Initialize transpose so fan_in == in_dim (matching nn.Linear(in_dim, r))
        nn.init.kaiming_uniform_(self.lora_A.t(), a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """Compute exact merged weight delta of shape (in_dim, out_dim)."""
        return (self.lora_A @ self.lora_B) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = self.lora_dropout(x).permute(0, 2, 3, 1)  # (B, H, W, in_dim)
        delta = (h @ self.lora_A) @ self.lora_B       # (B, H, W, out_dim)
        return out + delta.permute(0, 3, 1, 2) * self.scaling

    @torch.no_grad()
    def merged_module(self) -> nn.Module:
        """Fold LoRA update into self.base.W and return the plain NIN module."""
        dw = self.delta_weight().to(dtype=self.base.W.dtype, device=self.base.W.device)
        self.base.W.data.add_(dw)
        return self.base


# ----------------------------------------------------------- inject / merge API
def iter_lora_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return list of (qualified_name, module) for all LoRA wrappers in model."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, (LoRAConv2d, LoRANIN))
    ]


def lora_delta_norm(model: nn.Module) -> float:
    """Compute global Frobenius norm sqrt(sum ||dW||_F^2) across all LoRA adapters."""
    sq = 0.0
    with torch.no_grad():
        for _, mod in iter_lora_modules(model):
            dw = mod.delta_weight()
            sq += float(dw.float().pow(2).sum().item())
    return math.sqrt(sq)


def inject_lora(
    model: nn.Module,
    preset: str = "dec_all",
    r: int = 4,
    alpha: float = 4.0,
    dropout: float = 0.05,
) -> Dict:
    """
    Freeze the entire model and inject LoRA adapters (plus optional unfrozen heads)
    according to `preset`.

    Must be called AFTER loading the pretrained checkpoint with strict=True and
    copying its EMA weights into live parameters.
    """
    if preset not in LORA_PRESETS:
        raise ValueError(f"Unknown LoRA preset '{preset}'. Choices: {sorted(LORA_PRESETS)}")

    if not hasattr(model, "dnn") or not hasattr(model.dnn, "all_modules"):
        raise ValueError("Expected model.dnn.all_modules (NCSNpp backbone)")
    all_modules = model.dnn.all_modules
    if len(all_modules) != 34:
        raise ValueError(
            f"Expected 34 modules in NCSN++M discriminative backbone, got {len(all_modules)}"
        )

    cfg = LORA_PRESETS[preset]

    # 1. Freeze every backbone parameter
    total_base_params = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False

    wrapped_layers: List[str] = []
    unfrozen_layers: List[str] = []

    # 2. Wrap target 3x3 Conv_0 / Conv_1 inside ResnetBlockBigGANpp
    for idx in cfg["conv_blocks"]:
        block = all_modules[idx]
        for attr in ("Conv_0", "Conv_1"):
            conv = getattr(block, attr, None)
            if not isinstance(conv, nn.Conv2d) or conv.kernel_size != (3, 3):
                raise RuntimeError(
                    f"all_modules[{idx}].{attr} expected 3x3 nn.Conv2d, got {conv}"
                )
            setattr(block, attr, LoRAConv2d(conv, r=r, alpha=alpha, dropout=dropout))
            wrapped_layers.append(f"dnn.all_modules.{idx}.{attr}")

    # 3. Wrap target NIN layers inside AttnBlockpp (if requested, e.g. attn_only)
    for idx in cfg["nin_blocks"]:
        block = all_modules[idx]
        for attr in ("NIN_0", "NIN_1", "NIN_2", "NIN_3"):
            nin = getattr(block, attr, None)
            if nin is None or not hasattr(nin, "W"):
                raise RuntimeError(f"all_modules[{idx}].{attr} expected NIN, got {nin}")
            setattr(block, attr, LoRANIN(nin, r=r, alpha=alpha, dropout=dropout))
            wrapped_layers.append(f"dnn.all_modules.{idx}.{attr}")

    # 4. Optional unfrozen progressive output heads + output_layer
    if cfg["unfreeze_heads"]:
        for idx in PROG_HEAD_INDICES:
            mod = all_modules[idx]
            if not isinstance(mod, nn.Conv2d):
                raise RuntimeError(f"all_modules[{idx}] expected progressive Conv2d, got {mod}")
            for p in mod.parameters():
                p.requires_grad = True
            unfrozen_layers.append(f"dnn.all_modules.{idx}")
        for p in model.dnn.output_layer.parameters():
            p.requires_grad = True
        unfrozen_layers.append("dnn.output_layer")

    # 5. Optional unfrozen input conv + Combine 1x1 layers
    if cfg["unfreeze_io"]:
        for idx in INPUT_IO_INDICES:
            mod = all_modules[idx]
            for p in mod.parameters():
                p.requires_grad = True
            unfrozen_layers.append(f"dnn.all_modules.{idx}")

    lora_params = sum(
        p.numel()
        for _, m in iter_lora_modules(model)
        for p in m.parameters()
        if p.requires_grad
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unfrozen_head_params = trainable_params - lora_params

    return {
        "preset": preset,
        "rank": int(r),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "base_params": int(total_base_params),
        "lora_params": int(lora_params),
        "unfrozen_head_params": int(unfrozen_head_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_base_params, 4),
        "num_wrapped_layers": len(wrapped_layers),
        "wrapped_layers": wrapped_layers,
        "unfrozen_layers": unfrozen_layers,
    }


def extract_trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extract only trainable tensors (LoRA A/B + any unfrozen head weights) on CPU.
    Useful for lightweight (~1 MB) adapter checkpoints and future MoE-LoRA composition.
    """
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def merge_and_unload_lora(model: nn.Module) -> int:
    """
    In-place merge every LoRAConv2d / LoRANIN into its wrapped base layer and
    replace the wrapper with the plain base module so the resulting state_dict
    matches a vanilla DiscriminativeModel with strict=True.

    Returns the number of merged layers.
    """
    merged_count = 0
    # Snapshot list first so we do not mutate the tree while traversing
    targets = iter_lora_modules(model)
    for full_name, lora_mod in targets:
        parts = full_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr = parts[-1]
        setattr(parent, attr, lora_mod.merged_module())
        merged_count += 1
    return merged_count
