"""
EXP 08 - Data Augmentation Primitives for Pathological Speech Enhancement
(grounded in arXiv:2602.14671: Hou, Hermann & Kodrasi, Idiap/EPFL, EUSIPCO 2026).

Implements the three winning augmentation strategies identified in arXiv:2602.14671
for predictive speech enhancement under strict zero-leakage guarantees:
  1. Noise Augmentation (`load_tr_chime3_noises`, `mix_clean_with_noise`):
     On-the-fly remixing of clean pathological speech with tr-exclusive CHiME-3
     CH5 background recordings at Uniform[-6, 14] dB SNR.
  2. Gentle Pitch-Preserving Time Stretching (`time_stretch_waveform`):
     Pure-PyTorch STFT phase vocoder (torchaudio.functional.phase_vocoder) with
     moderate tempo factor rate in [0.90, 1.10] applied to clean speech BEFORE
     noise mixing so background noise is never artificially stretched.
  3. Speech-Enhancement SpecMix (`apply_specmix_pair`):
     Strict binary time-frequency band mask M applied IDENTICALLY to both clean
     and noisy compressed STFT pairs (X1, Y1) and (X2, Y2) from PVQD tr:
         X_mix = M * X2 + (1 - M) * X1
         Y_mix = M * Y2 + (1 - M) * Y1
     Because M is strictly {0, 1}, every (f, t) bin stays mathematically exact
     even under nonlinear power-law spectral compression (|Z|^0.5).
"""

import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 16000


def load_tr_chime3_noises(
    build_stats_json: str = "datasets/libri_chime3/build_stats.json",
    chime_bg_dir: str = "datasets/chime3_noise_raw/CHiME3/data/audio/16kHz/backgrounds",
) -> List[np.ndarray]:
    """Load ONLY the 9 tr-exclusive CHiME-3 CH5 background sessions (zero cv/tt noise leakage)."""
    stats = json.loads(Path(build_stats_json).read_text(encoding="utf-8"))
    tr_sessions = stats["noise_sessions"]["tr"]
    bg_dir = Path(chime_bg_dir)
    noises: List[np.ndarray] = []
    loaded_names: List[str] = []
    for nt in sorted(tr_sessions.keys()):
        for fname in sorted(tr_sessions[nt]):
            p = bg_dir / fname
            if not p.is_file():
                raise SystemExit(f"Missing tr CHiME-3 noise session: {p}")
            arr, sr = sf.read(str(p), dtype="float32")
            assert sr == SR, f"{fname}: sr={sr} != {SR}"
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            noises.append(arr)
            loaded_names.append(fname)
    print(f"[exp08-da] Loaded {len(noises)} tr-exclusive CHiME-3 sessions: {loaded_names}")
    return noises


def mix_clean_with_noise(
    clean_np: np.ndarray,
    noise_pool: List[np.ndarray],
    snr_min: float = -6.0,
    snr_max: float = 14.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mix clean 1D waveform with a random non-silent CHiME-3 tr segment at Uniform[snr_min, snr_max] dB."""
    clean_np = np.asarray(clean_np, dtype=np.float32)
    n_full = noise_pool[int(np.random.randint(0, len(noise_pool)))]
    L = len(clean_np)
    if len(n_full) < L:
        reps = int(math.ceil(L / max(len(n_full), 1)))
        n_full = np.tile(n_full, reps)
    max_start = len(n_full) - L
    n_seg = None
    for _ in range(8):
        s = int(np.random.randint(0, max_start + 1)) if max_start > 0 else 0
        cand = n_full[s : s + L]
        if float(np.sqrt(np.mean(cand ** 2))) > 1e-4:
            n_seg = cand
            break
    if n_seg is None:
        n_seg = n_full[:L]

    snr_db = float(np.random.uniform(snr_min, snr_max))
    rms_s = float(np.sqrt(np.mean(clean_np ** 2) + 1e-12))
    rms_n = float(np.sqrt(np.mean(n_seg ** 2) + 1e-12))
    scaled_n = n_seg * (rms_s / (rms_n * (10.0 ** (snr_db / 20.0))))
    noisy = clean_np + scaled_n
    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean_np))))
    if peak > 0.99:
        scale = 0.99 / peak
        clean_np = clean_np * scale
        noisy = noisy * scale
    return clean_np.astype(np.float32), noisy.astype(np.float32)


def time_stretch_waveform(
    wav: torch.Tensor,
    rate: float,
    n_fft: int = 512,
    hop_length: int = 128,
) -> torch.Tensor:
    """
    Pitch-preserving time stretch via torchaudio STFT phase vocoder.

    Args:
        wav: (1, T) or (T,) float32 waveform (clean speech).
        rate: tempo factor (>1.0 speeds up / shortens; <1.0 slows down / lengthens).
              Recommended gentle range per arXiv:2602.14671: [0.90, 1.10].
    Returns:
        Stretched waveform with same rank as input, RMS-matched and clipped safely to [-0.99, 0.99].
    """
    if abs(rate - 1.0) < 1e-4:
        return wav
    is_1d = wav.ndim == 1
    x = wav.float() if is_1d else wav.squeeze(0).float()
    if x.numel() < n_fft * 2:
        return wav

    orig_rms = float(torch.sqrt(torch.mean(x * x) + 1e-12).item())
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    )
    phase_advance = torch.linspace(
        0.0,
        math.pi * hop_length,
        spec.size(-2),
        device=x.device,
        dtype=torch.float32,
    )[..., None]

    stretched_spec = torchaudio.functional.phase_vocoder(spec, rate=float(rate), phase_advance=phase_advance)
    target_len = max(n_fft, int(round(x.numel() / float(rate))))
    out = torch.istft(
        stretched_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=win,
        center=True,
        length=target_len,
    )
    if not torch.isfinite(out).all():
        return wav

    new_rms = float(torch.sqrt(torch.mean(out * out) + 1e-12).item())
    if new_rms > 1e-7:
        out = out * (orig_rms / new_rms)
    peak = float(out.abs().max().item())
    if peak > 0.99:
        out = out * (0.99 / peak)

    return out if is_1d else out.unsqueeze(0)


def build_specmix_mask(
    freq_bins: int,
    time_frames: int,
    max_time_bands: int = 2,
    max_freq_bands: int = 2,
    time_width_range: Tuple[float, float] = (0.08, 0.22),
    freq_width_range: Tuple[float, float] = (0.08, 0.22),
    max_total_ratio: float = 0.45,
) -> torch.Tensor:
    """
    Generate a binary (1, F, T) SpecMix time-frequency band mask M in {0.0, 1.0}.
    Follows SpecMix (Kim et al., 2021) as evaluated in arXiv:2602.14671:
    1-2 contiguous frequency bands and/or 1-2 contiguous time bands are replaced
    with the partner utterance, bounded so total replaced area stays within ~[10%, 45%].
    """
    mask = torch.zeros((1, freq_bins, time_frames), dtype=torch.float32)

    n_t = int(np.random.randint(0, max_time_bands + 1))
    n_f = int(np.random.randint(0, max_freq_bands + 1))
    if n_t == 0 and n_f == 0:
        if np.random.rand() < 0.5:
            n_t = 1
        else:
            n_f = 1

    for _ in range(n_t):
        w = max(1, int(round(time_frames * float(np.random.uniform(*time_width_range)))))
        start = int(np.random.randint(0, max(1, time_frames - w + 1)))
        cand = mask.clone()
        cand[:, :, start : start + w] = 1.0
        if float(cand.mean().item()) <= max_total_ratio or float(mask.mean().item()) == 0.0:
            mask = cand

    for _ in range(n_f):
        h = max(1, int(round(freq_bins * float(np.random.uniform(*freq_width_range)))))
        start = int(np.random.randint(0, max(1, freq_bins - h + 1)))
        cand = mask.clone()
        cand[:, start : start + h, :] = 1.0
        if float(cand.mean().item()) <= max_total_ratio or float(mask.mean().item()) == 0.0:
            mask = cand

    return mask


def apply_specmix_pair(
    X1: torch.Tensor,
    Y1: torch.Tensor,
    X2: torch.Tensor,
    Y2: torch.Tensor,
    max_time_bands: int = 2,
    max_freq_bands: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply identical binary SpecMix mask M to (X1, Y1) and (X2, Y2).

    Args:
        X1, Y1, X2, Y2: complex STFT tensors of shape (1, F, T).
    Returns:
        X_mix, Y_mix, mask
    """
    assert X1.shape == Y1.shape == X2.shape == Y2.shape, (
        f"SpecMix shape mismatch: {X1.shape}, {Y1.shape}, {X2.shape}, {Y2.shape}"
    )
    _, F, T = X1.shape
    mask = build_specmix_mask(
        freq_bins=F,
        time_frames=T,
        max_time_bands=max_time_bands,
        max_freq_bands=max_freq_bands,
    ).to(device=X1.device)
    inv_mask = 1.0 - mask
    X_mix = X1 * inv_mask + X2 * mask
    Y_mix = Y1 * inv_mask + Y2 * mask
    return X_mix, Y_mix, mask
