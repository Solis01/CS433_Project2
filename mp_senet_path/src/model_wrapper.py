"""
MP-SENet (MPNet) wrapper with:
  1. Exact state_dict compatibility with official yxlu-0102/MP-SENet checkpoints
     (`g_best_vb`, `g_best_dns`) using `strict=True`.
  2. Axis-matched `batch_first=True` TF-Transformer blocks:
     - Mathematically equivalent (<1e-5 max abs diff) to official MPNet at batch_size=1
       (where official `batch_first=False` swapped sequence/batch dims so
       `time_transformer` learned frequency-axis modeling and `freq_transformer`
       learned time-axis modeling).
     - Eliminates cross-batch leakage and quadratic O((B*T)^2) memory explosion for B > 1.
  3. Zero-overhead optional FiLM conditioning hooks reserved for Stage 3.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.audio_utils import mag_pha_istft, mag_pha_stft, pad_to_hop_multiple, rms_normalize
from src.paths import OFFICIAL_CKPTS, OFFICIAL_CONFIG_PATH


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def load_config(config_path: Optional[Union[str, Path]] = None) -> AttrDict:
    path = Path(config_path) if config_path is not None else OFFICIAL_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return AttrDict(json.load(f))


class LearnableSigmoid2d(nn.Module):
    def __init__(self, in_features: int, beta: float = 2.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features, 1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.beta * torch.sigmoid(self.slope.float() * x.float())


class SPConvTranspose2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, r: int = 1):
        super().__init__()
        self.pad1 = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)
        self.out_channels = out_channels
        self.conv = nn.Conv2d(
            in_channels, out_channels * r, kernel_size=kernel_size, stride=(1, 1)
        )
        self.r = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pad1(x)
        out = self.conv(x)
        batch_size, nchannels, h_dim, w_dim = out.shape
        out = out.view((batch_size, self.r, nchannels // self.r, h_dim, w_dim))
        out = out.permute(0, 2, 3, 4, 1)
        out = out.contiguous().view((batch_size, nchannels // self.r, h_dim, -1))
        return out


class DenseBlock(nn.Module):
    def __init__(self, h: AttrDict, kernel_size=(2, 3), depth: int = 4):
        super().__init__()
        self.h = h
        self.depth = depth
        self.dense_block = nn.ModuleList([])
        for i in range(depth):
            dilation = 2 ** i
            pad_length = dilation
            dense_conv = nn.Sequential(
                nn.ConstantPad2d((1, 1, pad_length, 0), value=0.0),
                nn.Conv2d(
                    h.dense_channel * (i + 1),
                    h.dense_channel,
                    kernel_size,
                    dilation=(dilation, 1),
                ),
                nn.InstanceNorm2d(h.dense_channel, affine=True),
                nn.PReLU(h.dense_channel),
            )
            self.dense_block.append(dense_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        for i in range(self.depth):
            x = self.dense_block[i](skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, h: AttrDict, in_channel: int = 2):
        super().__init__()
        self.h = h
        self.dense_conv_1 = nn.Sequential(
            nn.Conv2d(in_channel, h.dense_channel, (1, 1)),
            nn.InstanceNorm2d(h.dense_channel, affine=True),
            nn.PReLU(h.dense_channel),
        )
        self.dense_block = DenseBlock(h, depth=4)
        self.dense_conv_2 = nn.Sequential(
            nn.Conv2d(
                h.dense_channel, h.dense_channel, (1, 3), (1, 2), padding=(0, 1)
            ),
            nn.InstanceNorm2d(h.dense_channel, affine=True),
            nn.PReLU(h.dense_channel),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense_conv_1(x)  # [B, C, T, F]
        x = self.dense_block(x)   # [B, C, T, F]
        x = self.dense_conv_2(x)  # [B, C, T, F_down]
        return x


class MaskDecoder(nn.Module):
    def __init__(self, h: AttrDict, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(h, depth=4)
        self.mask_conv = nn.Sequential(
            SPConvTranspose2d(h.dense_channel, h.dense_channel, (1, 3), 2),
            nn.InstanceNorm2d(h.dense_channel, affine=True),
            nn.PReLU(h.dense_channel),
            nn.Conv2d(h.dense_channel, out_channel, (1, 2)),
        )
        self.lsigmoid = LearnableSigmoid2d(h.n_fft // 2 + 1, beta=h.beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense_block(x)
        x = self.mask_conv(x)
        x = x.permute(0, 3, 2, 1).squeeze(-1)  # [B, F, T]
        x = self.lsigmoid(x)
        return x


class PhaseDecoder(nn.Module):
    def __init__(self, h: AttrDict, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(h, depth=4)
        self.phase_conv = nn.Sequential(
            SPConvTranspose2d(h.dense_channel, h.dense_channel, (1, 3), 2),
            nn.InstanceNorm2d(h.dense_channel, affine=True),
            nn.PReLU(h.dense_channel),
        )
        self.phase_conv_r = nn.Conv2d(h.dense_channel, out_channel, (1, 2))
        self.phase_conv_i = nn.Conv2d(h.dense_channel, out_channel, (1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense_block(x)
        x = self.phase_conv(x)
        x_r = self.phase_conv_r(x).float()
        x_i = self.phase_conv_i(x).float()
        # Prevent 0/0 NaN or 1/eps explosion in atan2 backward when (x_r, x_i) -> (0, 0) in BF16
        x_r = x_r + torch.where(x_r >= 0.0, 1e-5, -1e-5)
        x = torch.atan2(x_i, x_r)
        x = x.permute(0, 3, 2, 1).squeeze(-1)  # [B, F, T]
        return x


class FFN(nn.Module):
    def __init__(self, d_model: int, bidirectional: bool = True, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(
            d_model, d_model * 2, 1, bidirectional=bidirectional, batch_first=True
        )
        self.linear = nn.Linear(d_model * 4 if bidirectional else d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        x = F.leaky_relu(x)
        x = self.dropout(x)
        x = self.linear(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, bidirectional: bool = True, dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, bidirectional=bidirectional, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xt = self.norm1(x)
        xt, _ = self.attention(
            xt,
            xt,
            xt,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout1(xt)
        xt = self.norm2(x)
        xt = self.ffn(xt)
        x = x + self.dropout2(xt)
        x = self.norm3(x)
        return x


class TSTransformerBlock(nn.Module):
    """
    Axis-matched `batch_first=True` dual-path Time-Frequency Transformer block.
    Matches official MP-SENet `g_best_vb` / `g_best_dns` weights exactly at B=1
    while remaining batch-independent and memory-efficient for any B >= 1.
    """

    def __init__(self, h: AttrDict):
        super().__init__()
        self.h = h
        self.time_transformer = TransformerBlock(d_model=h.dense_channel, n_heads=4)
        self.freq_transformer = TransformerBlock(d_model=h.dense_channel, n_heads=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.size()
        # Step 1: sequence along F (matches official `time_transformer` at B=1)
        x_f = x.permute(0, 2, 3, 1).contiguous().view(b * t, f, c)
        x_f = self.time_transformer(x_f) + x_f
        x_tf = x_f.view(b, t, f, c)
        # Step 2: sequence along T (matches official `freq_transformer` at B=1)
        x_t = x_tf.permute(0, 2, 1, 3).contiguous().view(b * f, t, c)
        x_t = self.freq_transformer(x_t) + x_t
        x_out = x_t.view(b, f, t, c).permute(0, 3, 2, 1).contiguous()
        return x_out


def _apply_film(
    x: torch.Tensor, params: Optional[Tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
    if params is None:
        return x
    gamma, beta = params
    return (1.0 + gamma) * x + beta


class MPNet(nn.Module):
    def __init__(self, h: AttrDict, num_tsblocks: Optional[int] = None):
        super().__init__()
        self.h = h
        n_blocks = int(
            num_tsblocks
            if num_tsblocks is not None
            else getattr(h, "num_tsconformers", 4)
        )
        self.num_tscblocks = n_blocks
        self.dense_encoder = DenseEncoder(h, in_channel=2)
        self.TSTransformer = nn.ModuleList(
            [TSTransformerBlock(h) for _ in range(n_blocks)]
        )
        self.mask_decoder = MaskDecoder(h, out_channel=1)
        self.phase_decoder = PhaseDecoder(h, out_channel=1)
        self.grad_checkpointing = False

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        self.grad_checkpointing = bool(enabled)

    def forward(
        self,
        noisy_amp: torch.Tensor,
        noisy_pha: torch.Tensor,
        film_params: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # noisy_amp, noisy_pha: [B, F, T]
        x = torch.stack((noisy_amp, noisy_pha), dim=-1).permute(0, 3, 2, 1)  # [B, 2, T, F]
        x = self.dense_encoder(x)

        for i in range(self.num_tscblocks):
            if self.grad_checkpointing and self.training and x.requires_grad:
                x = grad_checkpoint(self.TSTransformer[i], x, use_reentrant=False)
            else:
                x = self.TSTransformer[i](x)
            if film_params is not None:
                x = _apply_film(x, film_params.get(f"ts_{i}"))

        x_mask = _apply_film(x, film_params.get("mask_dec")) if film_params else x
        x_phase = _apply_film(x, film_params.get("phase_dec")) if film_params else x

        denoised_amp = noisy_amp.float() * self.mask_decoder(x_mask).float()
        denoised_pha = self.phase_decoder(x_phase).float()
        denoised_com = torch.stack(
            (denoised_amp * torch.cos(denoised_pha), denoised_amp * torch.sin(denoised_pha)),
            dim=-1,
        )
        return denoised_amp, denoised_pha, denoised_com


def resolve_ckpt_path(ckpt: Union[str, Path]) -> Path:
    key = str(ckpt).strip().lower()
    if key in OFFICIAL_CKPTS:
        return OFFICIAL_CKPTS[key]
    return Path(ckpt)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_mpsenet(
    ckpt: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Tuple[MPNet, AttrDict, dict]:
    ckpt_path = resolve_ckpt_path(ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if config_path is None:
        sibling_cfg = ckpt_path.parent / "config.json"
        config_path = sibling_cfg if sibling_cfg.is_file() else OFFICIAL_CONFIG_PATH
    h = load_config(config_path)

    model = MPNet(h).to(device)
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(payload, dict) and "generator" in payload:
        state_dict = payload["generator"]
    elif isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload

    # Strip optional DDP 'module.' prefix
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=strict)
    return model, h, payload if isinstance(payload, dict) else {}


@torch.no_grad()
def enhance_waveform(
    model: MPNet,
    noisy_1d: torch.Tensor,
    h: AttrDict,
    device: Union[str, torch.device],
    film_params: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> torch.Tensor:
    """
    Whole-utterance enhancement for a 1D waveform [T_orig] with:
      - Unit-RMS normalization and exact inverse scaling
      - Right padding to a multiple of hop_size and exact crop to T_orig
    Returns float32 CPU 1D tensor of exact length T_orig.
    """
    noisy = noisy_1d.reshape(-1).to(device=device, dtype=torch.float32)
    t_orig = noisy.shape[0]
    noisy_norm, norm_factor = rms_normalize(noisy)
    noisy_pad, _ = pad_to_hop_multiple(noisy_norm, hop_size=int(h.hop_size))
    t_pad = noisy_pad.shape[0]

    noisy_amp, noisy_pha, _ = mag_pha_stft(
        noisy_pad.unsqueeze(0),
        n_fft=int(h.n_fft),
        hop_size=int(h.hop_size),
        win_size=int(h.win_size),
        compress_factor=float(h.compress_factor),
    )
    amp_g, pha_g, _ = model(noisy_amp, noisy_pha, film_params=film_params)
    audio_g = mag_pha_istft(
        amp_g,
        pha_g,
        n_fft=int(h.n_fft),
        hop_size=int(h.hop_size),
        win_size=int(h.win_size),
        compress_factor=float(h.compress_factor),
        length=t_pad,
    ).squeeze(0)
    audio_g = audio_g[:t_orig] / norm_factor
    return audio_g.detach().cpu().float()
