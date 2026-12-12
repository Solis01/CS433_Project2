"""
Lightweight CPU unit tests for the CS433_Project2 (seed=433) split pipeline in mp_senet_path.

Run on login node from `mp_senet_path/` with:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        .venv/bin/python tests/test_cs433_cpu.py
"""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import StaticManifestDataset, assert_speaker_disjoint, load_manifest_rows
from src.dynamic_aug import DynamicPVQDDataset
from src.enroll_dataset import (
    DynamicEnrollmentPVQDDataset,
    build_deterministic_eval_enroll_map,
    extract_sentence_id,
)
from src.paths import PVQD_CS433_MANIFEST


def main():
    assert PVQD_CS433_MANIFEST.is_file(), f"Missing {PVQD_CS433_MANIFEST}"
    tr_rows = load_manifest_rows(PVQD_CS433_MANIFEST, "tr")
    cv_rows = load_manifest_rows(PVQD_CS433_MANIFEST, "cv")
    tt_rows = load_manifest_rows(PVQD_CS433_MANIFEST, "tt")
    assert len(tr_rows) == 1230, len(tr_rows)
    assert len(cv_rows) == 269, len(cv_rows)
    assert len(tt_rows) == 264, len(tt_rows)
    assert_speaker_disjoint(tr_rows, cv_rows, "tr", "cv")
    assert_speaker_disjoint(tr_rows, tt_rows, "tr", "tt")
    assert_speaker_disjoint(cv_rows, tt_rows, "cv", "tt")
    print("[1/4] Manifest split counts & zero speaker overlap OK (1230 / 269 / 264)")

    # 2. StaticManifestDataset (Stage 1)
    s1_tr = StaticManifestDataset(PVQD_CS433_MANIFEST, split="tr", segment_size=32000, is_train=True, preload=False)
    s1_cv = StaticManifestDataset(PVQD_CS433_MANIFEST, split="cv", segment_size=32000, is_train=False, preload=False)
    assert len(s1_tr) == 1230 and len(s1_cv) == 269
    item = s1_tr[0]
    assert item["clean"].shape == (32000,) and item["noisy"].shape == (32000,)
    assert torch.isfinite(item["clean"]).all() and torch.isfinite(item["noisy"]).all()
    print("[2/4] StaticManifestDataset (Stage 1) OK")

    # 3. DynamicPVQDDataset (Stage 2 - strictly tr-only 9 CHiME-3 noise sessions)
    s2_tr = DynamicPVQDDataset(
        PVQD_CS433_MANIFEST, split="tr", segment_size=32000, p_static=0.15,
        preload_speech=False, preload_noise=False
    )
    assert len(s2_tr) == 1230
    d_item = s2_tr[0]
    assert d_item["clean"].shape == (32000,) and d_item["noisy"].shape == (32000,)
    assert torch.isfinite(d_item["noisy"]).all()
    print("[3/4] DynamicPVQDDataset (Stage 2, 9 tr-only CHiME-3 sessions) OK")

    # 4. DynamicEnrollmentPVQDDataset + Eval enrollment maps (Stage 3, incl. PT123 1-utt speaker!)
    s3_tr = DynamicEnrollmentPVQDDataset(
        PVQD_CS433_MANIFEST, split="tr", segment_size=32000, enroll_size=32000,
        p_static=0.15, p_drop_enroll=0.25, preload_speech=False, preload_noise=False
    )
    assert len(s3_tr) == 1230
    e_item = s3_tr[0]
    assert e_item["enroll"].shape == (32000,) and torch.isfinite(e_item["enroll"]).all()

    matched_map = build_deterministic_eval_enroll_map(tt_rows, enroll_mode="matched", seed=433)
    mismatched_map = build_deterministic_eval_enroll_map(tt_rows, enroll_mode="mismatched", seed=433)
    blind_map = build_deterministic_eval_enroll_map(tt_rows, enroll_mode="blind", seed=433)

    n_matched = sum(1 for v in matched_map.values() if v is not None)
    none_fns = [k for k, v in matched_map.items() if v is None]
    assert n_matched == 263, f"Expected 263 matched enrollments (264 minus 1-utt PT123), got {n_matched}"
    assert len(none_fns) == 1 and none_fns[0].startswith("PT123_"), f"Unexpected blind fallback: {none_fns}"
    for r in tt_rows:
        m_row = matched_map[r["filename"]]
        if m_row is not None:
            assert m_row["speaker_id"] == r["speaker_id"]
            assert m_row["filename"] != r["filename"]
            assert extract_sentence_id(m_row["filename"]) != extract_sentence_id(r["filename"])
        mm_row = mismatched_map[r["filename"]]
        assert mm_row is not None and mm_row["speaker_id"] != r["speaker_id"]
        assert blind_map[r["filename"]] is None
    print(f"[4/4] Stage 3 Enrollment Dataset & Eval maps OK (263 matched + 1 graceful blind fallback: {none_fns[0]})")
    print("ALL CS433 CPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
