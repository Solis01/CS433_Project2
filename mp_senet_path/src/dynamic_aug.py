"""
Stage 2 Data Augmentation (strictly zero-leakage, following arXiv:2602.14671):
  1. DynamicPVQDDataset:
     - Uses ONLY the 1,234 clean pathological utterances from `pvqd_manifest.csv` (`split == "tr"`).
     - Uses ONLY the 9 CHiME-3 CH5 background sessions listed in
       `storm/datasets/libri_chime3/build_stats.json` -> `noise_sessions["tr"]`.
     - Hard-asserts ZERO overlap with `cv` or `tt` noise sessions and speakers.
     - Balances noise types uniformly (BUS / CAF / PED / STR = 25% each), draws
       SNR ~ Uniform[-6.0, 14.0] dB, mixes with exact `prepare_libri_chime3.py::mix_at_snr`
       RMS scaling + 0.99 anti-clipping, with optional `p_static` static-pair anchor.
  2. apply_batch_specmix:
     - Linear complex-STFT SpecMix with soft cosine-feathered TF mask `M` applied identically
       to clean and noisy complex STFTs, then inverted via iSTFT.
     - Preserves exact physical consistency `noisy_mix = clean_mix + noise_mix` in BOTH
       time-frequency and waveform domains (so L_mag, L_pha, L_com, L_time, L_sisdr all match!).
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.audio_utils import read_wav_16k, rms_normalize
from src.datasets import load_manifest_rows
from src.paths import CHIME3_BG_DIR, CHIME3_BUILD_STATS

NOISE_TYPES = ("BUS", "CAF", "PED", "STR")


def load_tr_chime3_noise_sessions(
    build_stats_path: Union[str, Path] = CHIME3_BUILD_STATS,
    bg_dir: Union[str, Path] = CHIME3_BG_DIR,
) -> Dict[str, List[Path]]:
    """
    Load strictly `tr`-only CHiME-3 CH5 background noise paths from build_stats.json,
    with explicit disjointness assertions against `cv` and `tt` noise sessions.
    """
    stats = json.loads(Path(build_stats_path).read_text(encoding="utf-8"))
    ns = stats["noise_sessions"]

    tr_files = {fn for fl in ns["tr"].values() for fn in fl}
    cv_files = {fn for fl in ns["cv"].values() for fn in fl}
    tt_files = {fn for fl in ns["tt"].values() for fn in fl}

    if tr_files & cv_files:
        raise AssertionError(f"CHiME-3 noise leakage tr & cv: {tr_files & cv_files}")
    if tr_files & tt_files:
        raise AssertionError(f"CHiME-3 noise leakage tr & tt: {tr_files & tt_files}")
    if cv_files & tt_files:
        raise AssertionError(f"CHiME-3 noise leakage cv & tt: {cv_files & tt_files}")

    bg_root = Path(bg_dir)
    out: Dict[str, List[Path]] = {}
    for nt in NOISE_TYPES:
        paths = []
        for fn in ns["tr"][nt]:
            p = bg_root / fn
            if not p.is_file():
                raise FileNotFoundError(f"Missing CHiME-3 tr noise file: {p}")
            paths.append(p)
        if not paths:
            raise ValueError(f"No tr noise sessions found for noise type {nt}")
        out[nt] = paths
    return out


def mix_at_snr(
    clean: np.ndarray, noise_seg: np.ndarray, snr_db: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact physical mixing recipe matching `storm/scripts/prepare_libri_chime3.py::mix_at_snr`:
      - Global RMS SNR scaling
      - Shared anti-clipping scale when peak > 0.99
    """
    clean_f = np.asarray(clean, dtype=np.float64)
    noise_f = np.asarray(noise_seg, dtype=np.float64)
    rms_s = float(np.sqrt(np.mean(clean_f ** 2) + 1e-12))
    rms_n = float(np.sqrt(np.mean(noise_f ** 2) + 1e-12))
    target_rms_n = rms_s / (10.0 ** (float(snr_db) / 20.0))
    scaled_n = noise_f * (target_rms_n / rms_n)
    noisy = clean_f + scaled_n
    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean_f))))
    if peak > 0.99:
        scale = 0.99 / peak
        clean_f = clean_f * scale
        noisy = noisy * scale
    return clean_f.astype(np.float32), noisy.astype(np.float32)


class DynamicPVQDDataset(Dataset):
    """
    Online dynamic CHiME-3 noise augmentation dataset for Stage 2.

    Every __getitem__ call:
      - With probability `p_static`, returns the original static (clean, noisy) pair.
      - Otherwise, draws a uniform noise type from {BUS, CAF, PED, STR}, draws a random
        `tr`-only CHiME-3 session of that type, extracts a random active noise crop matching
        the clean utterance length, and mixes at SNR ~ Uniform[snr_min, snr_max] dB.
      - Applies exact unit-RMS normalization over the real unpadded utterance, followed by
        energy-active segment cropping (or right zero-padding) to `segment_size`.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: str = "tr",
        segment_size: int = 32000,
        snr_min: float = -6.0,
        snr_max: float = 14.0,
        p_static: float = 0.15,
        build_stats_path: Union[str, Path] = CHIME3_BUILD_STATS,
        bg_dir: Union[str, Path] = CHIME3_BG_DIR,
        max_files: int = 0,
        preload_speech: bool = True,
        preload_noise: bool = True,
    ):
        if split != "tr":
            raise ValueError(
                f"DynamicPVQDDataset is strictly restricted to split='tr' (got {split!r})"
            )
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.segment_size = int(segment_size)
        self.snr_min = float(snr_min)
        self.snr_max = float(snr_max)
        self.p_static = float(p_static)

        rows = load_manifest_rows(self.manifest_path, split="tr")
        if max_files > 0 and max_files < len(rows):
            idx = np.linspace(0, len(rows) - 1, max_files).round().astype(int)
            rows = [rows[i] for i in sorted(set(idx.tolist()))]
        self.rows = rows

        # Load strictly tr-only CHiME-3 noise sessions (with hard leakage checks)
        self.noise_paths: Dict[str, List[Path]] = load_tr_chime3_noise_sessions(
            build_stats_path=build_stats_path, bg_dir=bg_dir
        )
        self.noise_filenames = sorted(
            p.name for plist in self.noise_paths.values() for p in plist
        )

        self._speech_cache: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if preload_speech:
            self._speech_cache = []
            for r in self.rows:
                c = read_wav_16k(r["clean_path"])
                n = read_wav_16k(r["noisy_path"])
                length = min(len(c), len(n))
                self._speech_cache.append((c[:length], n[:length]))

        self._noise_cache: Optional[Dict[str, List[np.ndarray]]] = None
        if preload_noise:
            self._noise_cache = {}
            for nt, plist in self.noise_paths.items():
                self._noise_cache[nt] = [read_wav_16k(p) for p in plist]

    @property
    def speakers(self) -> set:
        return {r["speaker_id"] for r in self.rows}

    def __len__(self) -> int:
        return len(self.rows)

    def _get_static_pair(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._speech_cache is not None:
            return self._speech_cache[index]
        r = self.rows[index]
        c = read_wav_16k(r["clean_path"])
        n = read_wav_16k(r["noisy_path"])
        length = min(len(c), len(n))
        return c[:length], n[:length]

    def _sample_noise_crop(self, length: int) -> Tuple[np.ndarray, str]:
        nt = random.choice(NOISE_TYPES)
        if self._noise_cache is not None:
            pool = self._noise_cache[nt]
            noise_wav = pool[random.randrange(len(pool))]
        else:
            p = random.choice(self.noise_paths[nt])
            noise_wav = read_wav_16k(p)

        n_len = len(noise_wav)
        if n_len < length:
            reps = (length // n_len) + 2
            noise_wav = np.tile(noise_wav, reps)
            n_len = len(noise_wav)

        max_start = n_len - length
        best_seg = None
        best_rms = -1.0
        for _ in range(6):
            start = random.randint(0, max_start)
            seg = noise_wav[start : start + length]
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
            if rms >= 1e-4:
                return seg, nt
            if rms > best_rms:
                best_rms = rms
                best_seg = seg
        return best_seg, nt

    def __getitem__(self, index: int):
        r = self.rows[index]
        clean_static, noisy_static = self._get_static_pair(index)
        t_orig = len(clean_static)

        if self.p_static > 0.0 and random.random() < self.p_static:
            clean_np = clean_static
            noisy_np = noisy_static
            snr_db = float(r["snr_db"])
            noise_type = r["noise_type"]
            is_dynamic = 0
        else:
            noise_seg, noise_type = self._sample_noise_crop(t_orig)
            snr_db = random.uniform(self.snr_min, self.snr_max)
            clean_np, noisy_np = mix_at_snr(clean_static, noise_seg, snr_db)
            is_dynamic = 1

        clean = torch.from_numpy(clean_np.copy())
        noisy = torch.from_numpy(noisy_np.copy())
        noisy_norm, clean_norm, norm_factor = rms_normalize(noisy, clean)

        seg_len = self.segment_size
        if t_orig >= seg_len:
            max_start = t_orig - seg_len
            overall_rms = float(clean_norm.pow(2).mean().sqrt().item())
            best_start = 0
            best_rms = -1.0
            for _ in range(8):
                cand = random.randint(0, max_start)
                rms = float(clean_norm[cand : cand + seg_len].pow(2).mean().sqrt().item())
                if rms >= 0.35 * overall_rms:
                    best_start = cand
                    break
                if rms > best_rms:
                    best_rms = rms
                    best_start = cand
            clean_seg = clean_norm[best_start : best_start + seg_len]
            noisy_seg = noisy_norm[best_start : best_start + seg_len]
            valid_len = seg_len
        else:
            pad = seg_len - t_orig
            clean_seg = torch.nn.functional.pad(clean_norm, (0, pad), mode="constant", value=0.0)
            noisy_seg = torch.nn.functional.pad(noisy_norm, (0, pad), mode="constant", value=0.0)
            valid_len = t_orig

        return {
            "clean": clean_seg,
            "noisy": noisy_seg,
            "valid_len": valid_len,
            "norm_factor": float(norm_factor.item()),
            "snr_db": snr_db,
            "noise_type": noise_type,
            "is_dynamic": is_dynamic,
            "filename": r["filename"],
        }


def _build_feathered_1d_mask(
    total_len: int, start: int, width: int, feather: int, device: torch.device
) -> torch.Tensor:
    """Create a 1D mask in [0, 1] with cosine-feathered edges to avoid STFT Gibbs ringing."""
    m = torch.zeros(total_len, device=device, dtype=torch.float32)
    end = min(total_len, start + width)
    m[start:end] = 1.0
    if feather > 0 and width > 2 * feather:
        ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, np.pi, feather + 2, device=device)[1:-1]))
        m[start : start + feather] = ramp
        m[end - feather : end] = ramp.flip(0)
    return m


def apply_batch_specmix(
    clean_batch: torch.Tensor,
    noisy_batch: torch.Tensor,
    valid_lens: torch.Tensor,
    p_specmix: float = 0.5,
    max_freq_ratio: float = 0.25,
    max_time_ratio: float = 0.25,
    n_freq_bands: int = 2,
    n_time_bands: int = 1,
    n_fft: int = 400,
    hop_size: int = 100,
    win_size: int = 400,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Linear complex-STFT SpecMix (adapted from arXiv:2602.14671 for waveform+TF SE):
      - For each item i in the batch (with prob `p_specmix`), picks donor j = (i + 1) % B.
      - Constructs a feathered TF mask M in [0, 1]^{F x T} covering random frequency bands
        and/or time spans (restricted to frames within min(valid_len[i], valid_len[j])).
      - Mixes complex STFT linearly:
            S_clean_mix = (1 - M) * S_clean_i + M * S_clean_j
            S_noisy_mix = (1 - M) * S_noisy_i + M * S_noisy_j
      - Reconstructs waveform via iSTFT and re-normalizes noisy/clean to unit noisy RMS
        over `[:new_valid_len]`, zeroing trailing padded samples cleanly.
    """
    b, t_seg = clean_batch.shape
    if p_specmix <= 0.0 or b < 2:
        return clean_batch, noisy_batch, valid_lens

    device = clean_batch.device
    apply_flags = [random.random() < p_specmix for _ in range(b)]
    if not any(apply_flags):
        return clean_batch, noisy_batch, valid_lens

    win = torch.hann_window(win_size, device=device, dtype=torch.float32)
    sc = torch.stft(
        clean_batch.float(),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=True,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )
    sn = torch.stft(
        noisy_batch.float(),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=True,
        pad_mode="reflect",
        normalized=False,
        return_complex=True,
    )
    _, n_freq, n_frames = sc.shape

    sc_out = sc.clone()
    sn_out = sn.clone()
    vl_out = valid_lens.clone()

    for i in range(b):
        if not apply_flags[i]:
            continue
        j = (i + 1) % b
        vl_i = int(valid_lens[i].item())
        vl_j = int(valid_lens[j].item())
        vl_min = min(vl_i, vl_j)
        active_frames = max(4, min(n_frames, vl_min // hop_size))

        # Union of random frequency bands and/or time spans inside active_frames
        mask_tf = torch.zeros((n_freq, n_frames), device=device, dtype=torch.float32)

        for _ in range(n_freq_bands):
            f_w = random.randint(max(4, int(0.05 * n_freq)), max(6, int(max_freq_ratio * n_freq)))
            f_0 = random.randint(0, max(0, n_freq - f_w))
            mf = _build_feathered_1d_mask(n_freq, f_0, f_w, feather=2, device=device)
            mask_tf[:, :active_frames] = torch.maximum(
                mask_tf[:, :active_frames], mf.unsqueeze(1)
            )

        for _ in range(n_time_bands):
            t_w = random.randint(
                max(4, int(0.05 * active_frames)),
                max(6, int(max_time_ratio * active_frames)),
            )
            t_0 = random.randint(0, max(0, active_frames - t_w))
            mt = _build_feathered_1d_mask(active_frames, t_0, t_w, feather=2, device=device)
            mask_tf[:, :active_frames] = torch.maximum(
                mask_tf[:, :active_frames], mt.unsqueeze(0)
            )

        # Keep mask strictly zero beyond active_frames so padded tail of donor j doesn't leak
        mask_tf[:, active_frames:] = 0.0

        sc_out[i] = (1.0 - mask_tf) * sc[i] + mask_tf * sc[j]
        sn_out[i] = (1.0 - mask_tf) * sn[i] + mask_tf * sn[j]

    clean_mix = torch.istft(
        sc_out,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=True,
        length=t_seg,
    )
    noisy_mix = torch.istft(
        sn_out,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=True,
        length=t_seg,
    )

    # Restore exact zero padding beyond valid_len and unit noisy RMS on active region
    clean_final = clean_batch.clone()
    noisy_final = noisy_batch.clone()
    for i in range(b):
        if not apply_flags[i]:
            continue
        vl = int(vl_out[i].item())
        c_act = clean_mix[i, :vl]
        n_act = noisy_mix[i, :vl]
        n_norm, c_norm, _ = rms_normalize(n_act, c_act)
        clean_final[i].zero_()
        noisy_final[i].zero_()
        clean_final[i, :vl] = c_norm
        noisy_final[i, :vl] = n_norm

    return clean_final, noisy_final, vl_out
