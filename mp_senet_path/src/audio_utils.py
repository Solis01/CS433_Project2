"""Audio I/O, RMS normalization, length-safe padding, and MP-SENet STFT/iSTFT."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SR = 16000


def read_wav_16k(path: Union[str, Path]) -> np.ndarray:
    """Read a 16 kHz mono float32 waveform (averages channels if multi-channel)."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} Hz")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.ascontiguousarray(wav, dtype=np.float32)


def write_wav_16k(
    path: Union[str, Path],
    wav: Union[np.ndarray, torch.Tensor],
    subtype: str = "PCM_16",
) -> Tuple[float, int]:
    """Write 16 kHz mono WAV clamped to [-1, 1] and return (raw_peak, n_clipped)."""
    if isinstance(wav, torch.Tensor):
        wav_np = wav.detach().cpu().float().reshape(-1).numpy()
    else:
        wav_np = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(wav_np)):
        raise ValueError(f"{path}: waveform contains non-finite values")
    peak = float(np.max(np.abs(wav_np))) if wav_np.size > 0 else 0.0
    n_clipped = int(np.sum(np.abs(wav_np) > 1.0))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(wav_np, -1.0, 1.0), SR, subtype=subtype)
    return peak, n_clipped


def rms_normalize(
    noisy: torch.Tensor,
    clean: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
):
    """
    Unit-RMS normalization matching official MP-SENet:
        norm_factor = sqrt(T / (sum(noisy^2) + eps))
    Applies the exact same norm_factor to `clean` when provided.
    Supports 1D [T] or 2D [B, T] tensors.
    """
    t_len = noisy.shape[-1]
    energy = torch.sum(noisy.pow(2), dim=-1, keepdim=True)
    norm_factor = torch.sqrt(float(t_len) / (energy + eps))
    noisy_norm = noisy * norm_factor
    if clean is None:
        return noisy_norm, norm_factor
    return noisy_norm, clean * norm_factor, norm_factor


def pad_to_hop_multiple(
    wav: torch.Tensor, hop_size: int = 100
) -> Tuple[torch.Tensor, int]:
    """
    Right-pad waveform [..., T_orig] so length is a multiple of hop_size.
    Guarantees center=True STFT -> iSTFT recovers exact T_orig samples with 0 delay.
    """
    t_orig = wav.shape[-1]
    rem = t_orig % hop_size
    if rem == 0:
        return wav, t_orig
    pad = hop_size - rem
    mode = "reflect" if t_orig > pad else "constant"
    if wav.ndim == 1:
        wav_pad = F.pad(wav.unsqueeze(0), (0, pad), mode=mode).squeeze(0)
    else:
        wav_pad = F.pad(wav, (0, pad), mode=mode)
    return wav_pad, t_orig


def mag_pha_stft(
    y: torch.Tensor,
    n_fft: int = 400,
    hop_size: int = 100,
    win_size: int = 400,
    compress_factor: float = 0.3,
    center: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Power-law compressed magnitude and wrapped phase STFT matching official MP-SENet.
    Input y: [B, T] -> returns mag [B, F, T_frames], pha [B, F, T_frames], com [B, F, T_frames, 2].
    """
    hann_window = torch.hann_window(win_size, device=y.device, dtype=y.dtype)
    stft_spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )
    stft_real = torch.view_as_real(stft_spec)
    mag = torch.sqrt(stft_real.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(stft_real[:, :, :, 1] + 1e-10, stft_real[:, :, :, 0] + 1e-5)
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(
    mag: torch.Tensor,
    pha: torch.Tensor,
    n_fft: int = 400,
    hop_size: int = 100,
    win_size: int = 400,
    compress_factor: float = 0.3,
    center: bool = True,
    length: Optional[int] = None,
) -> torch.Tensor:
    """Inverse STFT from power-law compressed magnitude [B, F, T_f] and phase [B, F, T_f]."""
    mag_decomp = torch.pow(mag.clamp_min(0.0), 1.0 / compress_factor)
    com = torch.complex(mag_decomp * torch.cos(pha), mag_decomp * torch.sin(pha))
    hann_window = torch.hann_window(win_size, device=mag.device, dtype=mag.dtype)
    wav = torch.istft(
        com,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=center,
        length=length,
    )
    return wav
