"""
Stage 3 Zero-Leakage Different-Sentence Speaker Enrollment Dataset & Pairing Utilities.

Strict anti-leakage guarantees:
  1. Parses CAPE-V sentence ID cleanly for both `_ENSS_<sent>_` and `_E_NSS_<sent>_`
     formats (plus general utterance-ID fallback for LibriSpeech / VBD).
  2. When pairing an utterance k of speaker s with an enrollment reference j:
     - Same split ONLY (`tr` pairs within `tr`; `cv` within `cv`; `tt` within `tt`)
     - Same `speaker_id` ONLY (for `matched` mode)
     - Strictly different `filename` AND strictly different `sentence_id` (zero text leakage!)
     - Single-utterance speaker in `tr` gracefully falls back to `has_enroll = 0` (blind)
  3. Supports `matched`, `blind`, and `mismatched` (wrong speaker, causal ablation) modes.
"""

import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from src.audio_utils import read_wav_16k, rms_normalize
from src.dynamic_aug import DynamicPVQDDataset
from src.paths import CHIME3_BG_DIR, CHIME3_BUILD_STATS

_PVQD_SENT_RE = re.compile(r"NSS_([A-Za-z]+)_")


def extract_sentence_id(filename: str) -> str:
    """
    Extract canonical sentence identifier from filename:
      - PVQD: `BL08_ENSS_away_42_...` -> `away`; `Sj30001_E_NSS_blue_1615_...` -> `blue`
      - Libri/VBD/other: falls back to filename stem (each clip is a distinct sentence).
    """
    m = _PVQD_SENT_RE.search(filename)
    if m:
        return m.group(1).lower()
    return Path(filename).stem


def _crop_or_pad_clean(
    clean_np: np.ndarray, target_len: int, random_crop: bool = True
) -> Tuple[torch.Tensor, int]:
    """Unit-RMS normalize full utterance, then active-crop or zero-pad to target_len."""
    wav = torch.from_numpy(clean_np.copy())
    t_orig = int(wav.shape[0])
    wav_norm, _ = rms_normalize(wav)

    if t_orig >= target_len:
        if random_crop:
            max_start = t_orig - target_len
            overall_rms = float(wav_norm.pow(2).mean().sqrt().item())
            best_start = 0
            best_rms = -1.0
            for _ in range(8):
                cand = random.randint(0, max_start)
                rms = float(wav_norm[cand : cand + target_len].pow(2).mean().sqrt().item())
                if rms >= 0.35 * overall_rms:
                    best_start = cand
                    break
                if rms > best_rms:
                    best_rms = rms
                    best_start = cand
            seg = wav_norm[best_start : best_start + target_len]
        else:
            # Deterministic center crop for evaluation if longer than target_len
            start = (t_orig - target_len) // 2
            seg = wav_norm[start : start + target_len]
        return seg, target_len

    pad = target_len - t_orig
    seg = torch.nn.functional.pad(wav_norm, (0, pad), mode="constant", value=0.0)
    return seg, t_orig


def build_deterministic_eval_enroll_map(
    rows: List[Dict[str, str]],
    enroll_mode: str = "matched",
    seed: int = 42,
) -> Dict[str, Optional[Dict[str, str]]]:
    """
    Deterministically map each utterance filename -> enrollment row (or None for blind).

    enroll_mode:
      - 'blind': None for every utterance.
      - 'matched': same speaker, strictly different filename AND different sentence_id.
      - 'mismatched': strictly different speaker (deterministic cyclic/seeded pairing)
        for causal verification ablation!
    """
    if enroll_mode not in ("blind", "matched", "mismatched"):
        raise ValueError(f"Invalid enroll_mode={enroll_mode!r}")

    if enroll_mode == "blind":
        return {r["filename"]: None for r in rows}

    by_spk: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)
    for spk in by_spk:
        by_spk[spk].sort(key=lambda r: r["filename"])

    mapping: Dict[str, Optional[Dict[str, str]]] = {}

    if enroll_mode == "matched":
        for spk, items in by_spk.items():
            n = len(items)
            for idx, r in enumerate(items):
                cur_fn = r["filename"]
                cur_sent = extract_sentence_id(cur_fn)
                chosen = None
                for offset in range(1, n):
                    cand = items[(idx + offset) % n]
                    if (
                        cand["filename"] != cur_fn
                        and extract_sentence_id(cand["filename"]) != cur_sent
                    ):
                        chosen = cand
                        break
                if chosen is not None:
                    assert chosen["speaker_id"] == r["speaker_id"]
                    assert chosen["filename"] != cur_fn
                    assert extract_sentence_id(chosen["filename"]) != cur_sent
                mapping[cur_fn] = chosen
        return mapping

    # enroll_mode == "mismatched": pick a clean utterance from a strictly different speaker
    spks_sorted = sorted(by_spk.keys())
    if len(spks_sorted) < 2:
        raise ValueError("Need at least 2 speakers in split for mismatched enrollment ablation")
    rng = random.Random(seed)
    # Deterministic derangement of speakers
    other_spks = list(spks_sorted)
    shift = rng.randint(1, len(spks_sorted) - 1)
    for spk_idx, spk in enumerate(spks_sorted):
        wrong_spk = other_spks[(spk_idx + shift) % len(spks_sorted)]
        assert wrong_spk != spk
        wrong_items = by_spk[wrong_spk]
        for idx, r in enumerate(by_spk[spk]):
            cand = wrong_items[idx % len(wrong_items)]
            assert cand["speaker_id"] != r["speaker_id"]
            mapping[r["filename"]] = cand
    return mapping


class DynamicEnrollmentPVQDDataset(DynamicPVQDDataset):
    """
    Stage 3 training dataset:
      - Inherits DynamicPVQDDataset (strictly `tr` 1,234 clean + 9 `tr`-only CHiME-3 sessions).
      - Also returns a strictly different-sentence clean enrollment utterance from the same
        speaker (`enroll`, `enroll_valid_len`, `has_enroll`), with conditioning dropout
        `p_drop_enroll` so one unified model excels in BOTH personalized & blind modes.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: str = "tr",
        segment_size: int = 32000,
        enroll_size: int = 32000,
        snr_min: float = -6.0,
        snr_max: float = 14.0,
        p_static: float = 0.15,
        p_drop_enroll: float = 0.25,
        use_enrollment: bool = True,
        build_stats_path: Union[str, Path] = CHIME3_BUILD_STATS,
        bg_dir: Union[str, Path] = CHIME3_BG_DIR,
        max_files: int = 0,
        preload_speech: bool = True,
        preload_noise: bool = True,
    ):
        super().__init__(
            manifest_path=manifest_path,
            split=split,
            segment_size=segment_size,
            snr_min=snr_min,
            snr_max=snr_max,
            p_static=p_static,
            build_stats_path=build_stats_path,
            bg_dir=bg_dir,
            max_files=max_files,
            preload_speech=preload_speech,
            preload_noise=preload_noise,
        )
        self.enroll_size = int(enroll_size)
        self.p_drop_enroll = float(p_drop_enroll)
        self.use_enrollment = bool(use_enrollment)

        # Build index -> list of valid different-sentence same-speaker indices
        by_spk: Dict[str, List[int]] = defaultdict(list)
        self._sent_ids: List[str] = []
        for i, r in enumerate(self.rows):
            by_spk[r["speaker_id"]].append(i)
            self._sent_ids.append(extract_sentence_id(r["filename"]))

        self._enroll_candidates: List[List[int]] = []
        n_with_cands = 0
        for i, r in enumerate(self.rows):
            cur_sent = self._sent_ids[i]
            cands = [
                j
                for j in by_spk[r["speaker_id"]]
                if j != i and self._sent_ids[j] != cur_sent
            ]
            self._enroll_candidates.append(cands)
            if cands:
                n_with_cands += 1
        self.n_utts_with_enroll = n_with_cands

    def __getitem__(self, index: int):
        item = super().__getitem__(index)
        cands = self._enroll_candidates[index]

        if (
            (not self.use_enrollment)
            or (len(cands) == 0)
            or (self.p_drop_enroll > 0.0 and random.random() < self.p_drop_enroll)
        ):
            item["enroll"] = torch.zeros(self.enroll_size, dtype=torch.float32)
            item["enroll_valid_len"] = self.enroll_size
            item["has_enroll"] = 0.0
            item["enroll_filename"] = ""
            return item

        j = random.choice(cands)
        enroll_clean_np, _ = self._get_static_pair(j)
        enroll_seg, enroll_vl = _crop_or_pad_clean(
            enroll_clean_np, self.enroll_size, random_crop=True
        )
        item["enroll"] = enroll_seg
        item["enroll_valid_len"] = enroll_vl
        item["has_enroll"] = 1.0
        item["enroll_filename"] = self.rows[j]["filename"]
        return item
