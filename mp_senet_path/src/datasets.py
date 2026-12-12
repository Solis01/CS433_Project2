"""
Datasets for MP-SENet training and validation (strictly speaker-disjoint).

Stage 1: StaticManifestDataset
  - Reads exact static (clean, noisy) pairs from read-only `storm/datasets/pvqd_manifest.csv`
  - Enforces speaker disjointness checks when constructing train/val pairs
  - Computes RMS normalization over the real unpadded utterance BEFORE trailing zero-padding
    so short clips (< segment_size) keep identical input scale to whole-utterance inference
  - Returns `valid_len` so time-domain losses (SI-SDR / L1 / PESQ) mask out zero-padded tails
"""

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from src.audio_utils import read_wav_16k, rms_normalize


def load_manifest_rows(manifest_path: Union[str, Path], split: str) -> List[Dict[str, str]]:
    with Path(manifest_path).open("r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise ValueError(f"No rows found for split={split!r} in {manifest_path}")
    return rows


def assert_speaker_disjoint(
    rows_a: List[Dict[str, str]],
    rows_b: List[Dict[str, str]],
    label_a: str = "tr",
    label_b: str = "cv",
) -> None:
    spks_a = {r["speaker_id"] for r in rows_a}
    spks_b = {r["speaker_id"] for r in rows_b}
    overlap = spks_a & spks_b
    if overlap:
        raise AssertionError(
            f"Speaker leakage between {label_a} and {label_b}: {sorted(overlap)[:5]}"
        )


class StaticManifestDataset(Dataset):
    """
    Static paired (clean, noisy) dataset from a storm manifest CSV.

    For `is_train=True`:
      - Unit-RMS normalizes the full utterance using noisy RMS (shared factor on clean)
      - Randomly crops `segment_size` samples if T >= segment_size, else right zero-pads
      - Returns (clean_seg, noisy_seg, valid_len, norm_factor_scalar, filename)

    For `is_train=False` (validation, batch_size=1):
      - Returns whole utterance (clean_1d, noisy_1d, T_orig, filename) WITHOUT pre-padding,
        so validation runs exact whole-utterance enhancement identical to test inference.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: str,
        segment_size: int = 32000,
        is_train: bool = True,
        max_files: int = 0,
        preload: bool = False,
    ):
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.segment_size = int(segment_size)
        self.is_train = bool(is_train)

        rows = load_manifest_rows(self.manifest_path, split)
        if max_files > 0 and max_files < len(rows):
            idx = np.linspace(0, len(rows) - 1, max_files).round().astype(int)
            rows = [rows[i] for i in sorted(set(idx.tolist()))]
        self.rows = rows

        self._cache: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if preload:
            self._cache = []
            for r in self.rows:
                c = read_wav_16k(r["clean_path"])
                n = read_wav_16k(r["noisy_path"])
                length = min(len(c), len(n))
                self._cache.append((c[:length], n[:length]))

    @property
    def speakers(self) -> set:
        return {r["speaker_id"] for r in self.rows}

    def __len__(self) -> int:
        return len(self.rows)

    def _get_pair(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._cache is not None:
            return self._cache[index]
        r = self.rows[index]
        clean = read_wav_16k(r["clean_path"])
        noisy = read_wav_16k(r["noisy_path"])
        length = min(len(clean), len(noisy))
        return clean[:length], noisy[:length]

    def __getitem__(self, index: int):
        r = self.rows[index]
        clean_np, noisy_np = self._get_pair(index)
        clean = torch.from_numpy(clean_np.copy())
        noisy = torch.from_numpy(noisy_np.copy())
        t_orig = int(noisy.shape[0])

        if not self.is_train:
            return {
                "clean": clean,
                "noisy": noisy,
                "valid_len": t_orig,
                "filename": r["filename"],
                "speaker_id": r["speaker_id"],
                "noise_type": r["noise_type"],
                "snr_db": float(r["snr_db"]),
            }

        # Normalize using unpadded utterance RMS (matches inference scale)
        noisy_norm, clean_norm, norm_factor = rms_normalize(noisy, clean)

        seg_len = self.segment_size
        if t_orig >= seg_len:
            # Prefer energy-active crops (avoids pure-silence crops on 4-5s clips)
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
            "filename": r["filename"],
        }
