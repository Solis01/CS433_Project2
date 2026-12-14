"""
Configurable composite losses & MetricGAN PESQ discriminator for MP-SENet fine-tuning.

Supports:
  - Power-law compressed magnitude MSE loss (L_mag)
  - Anti-wrapping phase losses: IP + GD + IAF (L_pha)
  - Complex spectrum MSE loss (L_com)
  - STFT/iSTFT consistency loss (L_stft)
  - Valid-length masked time-domain L1 loss (L_time)
  - Valid-length masked scale-invariant SDR loss (L_sisdr, exact match to eval_metrics_general.py)
  - Optional MetricGAN PESQ discriminator (capped parallel CPU PESQ workers)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from pesq import pesq

from src.audio_utils import SR


def anti_wrapping_function(x: torch.Tensor) -> torch.Tensor:
    two_pi = 2.0 * np.pi
    return torch.abs(x - torch.round(x / two_pi) * two_pi)


def phase_losses(
    phase_r: torch.Tensor, phase_g: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Instantaneous phase (IP), group delay (GD), and instantaneous angular frequency (IAF)."""
    ip_loss = torch.mean(anti_wrapping_function(phase_r - phase_g))
    gd_loss = torch.mean(
        anti_wrapping_function(torch.diff(phase_r, dim=1) - torch.diff(phase_g, dim=1))
    )
    iaf_loss = torch.mean(
        anti_wrapping_function(torch.diff(phase_r, dim=2) - torch.diff(phase_g, dim=2))
    )
    return ip_loss, gd_loss, iaf_loss


def masked_l1_loss(
    ref: torch.Tensor, est: torch.Tensor, valid_lens: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Mean L1 waveform loss computed strictly over each sample's valid_len."""
    if valid_lens is None:
        return F.l1_loss(est, ref)
    losses = []
    for i in range(ref.size(0)):
        vl = int(valid_lens[i].item())
        losses.append(F.l1_loss(est[i, :vl], ref[i, :vl]))
    return torch.stack(losses).mean()


def masked_si_sdr_loss(
    ref: torch.Tensor,
    est: torch.Tensor,
    valid_lens: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    max_sdr_db: float = 35.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Negative SI-SDR loss (in dB) matching `storm/scripts/eval_metrics_general.py::si_sdr`,
    computed strictly over each utterance's valid_len (ignores zero-padded tails).

    Returns:
        loss: -mean(clamped_si_sdr_db)
        mean_sdr: mean unclamped si_sdr_db (detached, for logging)
    """
    sdrs = []
    raw_sdrs = []
    for i in range(ref.size(0)):
        vl = int(valid_lens[i].item()) if valid_lens is not None else ref.size(1)
        r = ref[i, :vl]
        e = est[i, :vl]
        r_energy = torch.dot(r, r) + eps
        alpha = torch.dot(e, r) / r_energy
        target = alpha * r
        noise = e - target
        ratio = (torch.dot(target, target) + eps) / (torch.dot(noise, noise) + eps)
        sdr_db = 10.0 * torch.log10(ratio)
        raw_sdrs.append(sdr_db.detach())
        sdrs.append(torch.clamp(sdr_db, min=-30.0, max=max_sdr_db))
    loss = -torch.stack(sdrs).mean()
    mean_sdr = torch.stack(raw_sdrs).mean()
    return loss, mean_sdr


class LearnableSigmoid1d(nn.Module):
    def __init__(self, in_features: int = 1, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.beta * torch.sigmoid(self.slope * x)


class MetricDiscriminator(nn.Module):
    """Exact MetricGAN PESQ discriminator architecture from official MP-SENet."""

    def __init__(self, dim: int = 16, in_channel: int = 2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_channel, dim, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim, affine=True),
            nn.PReLU(dim),
            nn.utils.spectral_norm(nn.Conv2d(dim, dim * 2, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 2, affine=True),
            nn.PReLU(dim * 2),
            nn.utils.spectral_norm(nn.Conv2d(dim * 2, dim * 4, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 4, affine=True),
            nn.PReLU(dim * 4),
            nn.utils.spectral_norm(nn.Conv2d(dim * 4, dim * 8, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 8, affine=True),
            nn.PReLU(dim * 8),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.utils.spectral_norm(nn.Linear(dim * 8, dim * 4)),
            nn.Dropout(0.3),
            nn.PReLU(dim * 4),
            nn.utils.spectral_norm(nn.Linear(dim * 4, 1)),
            LearnableSigmoid1d(1, beta=1.0),
        )

    def forward(self, clean_mag: torch.Tensor, est_mag: torch.Tensor) -> torch.Tensor:
        xy = torch.stack((clean_mag, est_mag), dim=1)
        return self.layers(xy)


def _safe_pesq_wb(clean_np: np.ndarray, est_np: np.ndarray, sr: int = SR) -> float:
    try:
        return float(pesq(sr, clean_np, est_np, "wb"))
    except Exception:
        return -1.0


def compute_batch_pesq_normalized(
    clean_batch: torch.Tensor,
    est_batch: torch.Tensor,
    valid_lens: Optional[torch.Tensor] = None,
    n_jobs: int = 4,
) -> Optional[torch.Tensor]:
    """
    Compute normalized PESQ-WB in [0, 1]: (pesq - 1.0) / 3.5 strictly over valid_len.
    Caps n_jobs <= 4 for 4-CPU SLURM nodes. Returns None if any sample fails PESQ.
    """
    clean_cpu = clean_batch.detach().cpu().numpy()
    est_cpu = est_batch.detach().cpu().numpy()
    b = clean_cpu.shape[0]
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(b):
        vl = int(valid_lens[i].item()) if valid_lens is not None else clean_cpu.shape[1]
        pairs.append((clean_cpu[i, :vl], est_cpu[i, :vl]))

    jobs = max(1, min(int(n_jobs), b, 4))
    if jobs == 1:
        scores = [_safe_pesq_wb(c, e) for c, e in pairs]
    else:
        # Process-based parallelism avoids ITU-T P.862 C static-state race conditions
        scores = Parallel(n_jobs=jobs)(
            delayed(_safe_pesq_wb)(c, e) for c, e in pairs
        )
    arr = np.asarray(scores, dtype=np.float32)
    if np.any(arr < 0.0) or not np.all(np.isfinite(arr)):
        return None
    norm = np.clip((arr - 1.0) / 3.5, 0.0, 1.0)
    return torch.from_numpy(norm)


class CompositeSELoss(nn.Module):
    """Configurable MP-SENet composite generator loss with optional SI-SDR term."""

    def __init__(
        self,
        w_mag: float = 0.9,
        w_pha: float = 0.3,
        w_com: float = 0.1,
        w_stft: float = 0.1,
        w_time: float = 0.2,
        w_sisdr: float = 0.05,
    ):
        super().__init__()
        self.w_mag = float(w_mag)
        self.w_pha = float(w_pha)
        self.w_com = float(w_com)
        self.w_stft = float(w_stft)
        self.w_time = float(w_time)
        self.w_sisdr = float(w_sisdr)

    def forward(
        self,
        clean_audio: torch.Tensor,
        est_audio: torch.Tensor,
        clean_mag: torch.Tensor,
        clean_pha: torch.Tensor,
        clean_com: torch.Tensor,
        est_mag: torch.Tensor,
        est_pha: torch.Tensor,
        est_com: torch.Tensor,
        est_com_hat: torch.Tensor,
        valid_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_mag = F.mse_loss(clean_mag, est_mag)
        loss_ip, loss_gd, loss_iaf = phase_losses(clean_pha, est_pha)
        loss_pha = loss_ip + loss_gd + loss_iaf
        loss_com = F.mse_loss(clean_com, est_com) * 2.0
        loss_stft = F.mse_loss(est_com, est_com_hat) * 2.0
        loss_time = masked_l1_loss(clean_audio, est_audio, valid_lens=valid_lens)
        loss_sisdr, batch_sdr_db = masked_si_sdr_loss(
            clean_audio, est_audio, valid_lens=valid_lens
        )

        total = (
            self.w_mag * loss_mag
            + self.w_pha * loss_pha
            + self.w_com * loss_com
            + self.w_stft * loss_stft
            + self.w_time * loss_time
            + self.w_sisdr * loss_sisdr
        )
        stats = {
            "loss_mag": float(loss_mag.item()),
            "loss_pha": float(loss_pha.item()),
            "loss_com": float(loss_com.item()),
            "loss_stft": float(loss_stft.item()),
            "loss_time": float(loss_time.item()),
            "loss_sisdr": float(loss_sisdr.item()),
            "batch_sisdr_db": float(batch_sdr_db.item()),
        }
        return total, stats
