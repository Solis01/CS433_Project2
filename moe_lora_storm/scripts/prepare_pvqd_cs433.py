"""
Build STORM-compatible CS433_Project2 speaker-independent PVQD-CHiME manifest and symlink split.

Aligns STORM 100% with teammates' shared CS433 split (`seed=433`: 206/45/45 speakers,
1230/269/264 utterances) and locks the exact same Balanced-16 speaker subset
(4M + 4F healthy vs 4M + 4F pathological = 16 speakers / 96 utterances) used in
`mp_senet_path/data_cs433/pvqd_manifest_cs433.csv`.

Strictly additive: writes ONLY `datasets/pvqd_manifest_cs433.csv`,
`datasets/pvqd_split_cs433/audio/{tr,cv,tt}/{clean,noisy}`, and
`datasets/pvqd_cs433_summary.json`. Never touches legacy `datasets/pvqd_manifest.csv`
or `datasets/pvqd_split/`.

Usage:
    python scripts/prepare_pvqd_cs433.py
    python scripts/prepare_pvqd_cs433.py --overwrite --check_wavlm_cache
"""

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

SPLIT_FILES = (
    ("tr", "pvqd_chime_train.csv"),
    ("cv", "pvqd_chime_val.csv"),
    ("tt", "pvqd_chime_test.csv"),
)

# Exact 16-speaker balanced test subset matching mp_senet_path/data_cs433/pvqd_manifest_cs433.csv
# (CS433 test has exactly 4 healthy male speakers: BL14, LA9022, SJ5017, SJ5019).
BALANCED16_SPEAKERS = {
    ("healthy", "M"): ["BL14", "LA9022", "SJ5017", "SJ5019"],
    ("healthy", "F"): ["SJ30006", "SJ4004", "SJ5001", "SJ5003"],
    ("pathological", "M"): ["NYU1023", "PT048", "PT061", "PT087"],
    ("pathological", "F"): ["LA7008", "LA8001", "NYU1007", "PT027"],
}
BALANCED16_SET = {s for group in BALANCED16_SPEAKERS.values() for s in group}

NOISE_SNR_RE = re.compile(r"_noise=(BUS|CAF|PED|STR)_snr=(-?\d+(?:\.\d+)?)\.wav$")


def main():
    ap = argparse.ArgumentParser(description="Prepare STORM CS433_Project2 PVQD-CHiME split")
    ap.add_argument(
        "--cs433_dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "splits" / "pvqd_chime",
        help="Directory containing pvqd_chime_{train,val,test}.csv",
    )
    ap.add_argument(
        "--audio_dir",
        type=Path,
        default=Path("datasets/pvqd_enh_chime_original/audio/tt"),
        help="Original PVQD-CHiME audio/tt directory containing clean/ and noisy/",
    )
    ap.add_argument(
        "--manifest_out",
        type=Path,
        default=Path("datasets/pvqd_manifest_cs433.csv"),
    )
    ap.add_argument(
        "--split_out",
        type=Path,
        default=Path("datasets/pvqd_split_cs433/audio"),
    )
    ap.add_argument(
        "--summary_out",
        type=Path,
        default=Path("datasets/pvqd_cs433_summary.json"),
    )
    ap.add_argument(
        "--wavlm_cache",
        type=Path,
        default=Path("datasets/pvqd_wavlm_l1to6_cache.pt"),
    )
    ap.add_argument("--check_wavlm_cache", action="store_true")
    ap.add_argument("--copy", action="store_true", help="Copy WAVs instead of creating symlinks")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing CS433 outputs")
    args = ap.parse_args()

    cs433_dir = args.cs433_dir.resolve()
    audio_dir = args.audio_dir.resolve()
    clean_dir = audio_dir / "clean"
    noisy_dir = audio_dir / "noisy"
    if not clean_dir.is_dir() or not noisy_dir.is_dir():
        raise SystemExit(f"Missing clean/ or noisy/ under {audio_dir}")

    manifest_out = args.manifest_out.resolve()
    split_out = args.split_out.resolve()
    summary_out = args.summary_out.resolve()

    if not args.overwrite:
        for p in (manifest_out, split_out.parent):
            if p.exists() or p.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {p} (pass --overwrite to rebuild)")
    else:
        if split_out.parent.exists():
            shutil.rmtree(split_out.parent)

    rows: List[Dict[str, str]] = []
    seen_files = set()
    speakers_by_split: Dict[str, set] = defaultdict(set)
    utts_by_split_spk: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for split_key, csv_name in SPLIT_FILES:
        src_csv = cs433_dir / csv_name
        if not src_csv.is_file():
            raise SystemExit(f"Missing CS433 split CSV: {src_csv}")
        with src_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            split_rows = []
            for r in reader:
                fn = r["filename"].strip()
                if fn in seen_files:
                    raise ValueError(f"Duplicate filename across splits: {fn}")
                seen_files.add(fn)

                m = NOISE_SNR_RE.search(fn)
                if not m:
                    raise ValueError(f"Unexpected filename format: {fn}")
                noise_type, snr_str = m.groups()
                spk = r["speaker_id"].strip().upper()
                diag_group = r["diag_group"].strip()
                diagnosis = r["diagnosis"].strip()
                gender = r["gender"].strip().upper()
                status = "healthy" if diag_group == "healthy" else "pathological"

                clean_p = clean_dir / fn
                noisy_p = noisy_dir / fn
                if not clean_p.is_file():
                    raise FileNotFoundError(f"Missing clean WAV: {clean_p}")
                if not noisy_p.is_file():
                    raise FileNotFoundError(f"Missing noisy WAV: {noisy_p}")

                in_bal16 = 1 if (split_key == "tt" and spk in BALANCED16_SET) else 0

                split_rows.append(
                    {
                        "sample_id": Path(fn).stem,
                        "speaker_id": spk,
                        "noise_type": noise_type,
                        "snr_db": str(float(snr_str)),
                        "filename": fn,
                        "split": split_key,
                        "clean_path": str(clean_p),
                        "noisy_path": str(noisy_p),
                        "status": status,
                        "gender": gender,
                        "diag_group": diag_group,
                        "diagnosis": diagnosis,
                        "in_balanced16": str(in_bal16),
                    }
                )
                speakers_by_split[split_key].add(spk)
                utts_by_split_spk[split_key][spk] += 1

            split_rows.sort(key=lambda x: x["filename"])
            rows.extend(split_rows)

    # Strict integrity assertions
    assert not (speakers_by_split["tr"] & speakers_by_split["cv"]), "tr/cv speaker overlap"
    assert not (speakers_by_split["tr"] & speakers_by_split["tt"]), "tr/tt speaker overlap"
    assert not (speakers_by_split["cv"] & speakers_by_split["tt"]), "cv/tt speaker overlap"

    file_counts = Counter(r["split"] for r in rows)
    spk_counts = {k: len(v) for k, v in speakers_by_split.items()}
    assert file_counts == {"tr": 1230, "cv": 269, "tt": 264}, f"Unexpected file counts: {file_counts}"
    assert spk_counts == {"tr": 206, "cv": 45, "tt": 45}, f"Unexpected speaker counts: {spk_counts}"

    # Verify Balanced-16 cell structure
    bal_rows = [r for r in rows if r["in_balanced16"] == "1"]
    assert all(r["split"] == "tt" for r in bal_rows), "Balanced-16 must only contain tt rows"
    assert len(bal_rows) == 96, f"Expected 96 Balanced-16 utterances, got {len(bal_rows)}"
    bal_cell_spks = defaultdict(set)
    bal_cell_utts = Counter()
    for r in bal_rows:
        cell = (r["status"], r["gender"])
        bal_cell_spks[cell].add(r["speaker_id"])
        bal_cell_utts[cell] += 1
    for cell, expected_spks in BALANCED16_SPEAKERS.items():
        got_spks = sorted(bal_cell_spks[cell])
        assert got_spks == sorted(expected_spks), f"Cell {cell}: expected {expected_spks}, got {got_spks}"
        assert bal_cell_utts[cell] == 24, f"Cell {cell}: expected 24 utts, got {bal_cell_utts[cell]}"

    # Identify single-utterance speakers per split (e.g., PT123 in tt)
    single_utt_spks = {
        sk: sorted(spk for spk, cnt in spk_map.items() if cnt < 2)
        for sk, spk_map in utts_by_split_spk.items()
    }

    # Optional WavLM cache coverage check
    wavlm_cache_ok = None
    if args.check_wavlm_cache:
        import torch

        cache = torch.load(str(args.wavlm_cache), map_location="cpu")
        all_fns = {r["filename"] for r in rows}
        miss_clean = all_fns - set(cache["clean"].keys())
        miss_noisy = all_fns - set(cache["noisy"].keys())
        assert not miss_clean, f"Missing {len(miss_clean)} clean keys in WavLM cache"
        assert not miss_noisy, f"Missing {len(miss_noisy)} noisy keys in WavLM cache"
        wavlm_cache_ok = True
        print(f"[wavlm_cache] verified 100% coverage of all {len(all_fns)} files in {args.wavlm_cache}")

    # Create symlink tree matching wsj0 SpecsDataModule layout
    for sk in ("tr", "cv", "tt"):
        for kind in ("clean", "noisy"):
            (split_out / sk / kind).mkdir(parents=True, exist_ok=True)

    for r in rows:
        fn = r["filename"]
        sk = r["split"]
        for kind, src_str in (("clean", r["clean_path"]), ("noisy", r["noisy_path"])):
            dst = split_out / sk / kind / fn
            if args.copy:
                shutil.copy2(src_str, dst)
            else:
                dst.symlink_to(src_str)

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id", "speaker_id", "noise_type", "snr_db", "filename", "split",
        "clean_path", "noisy_path", "status", "gender", "diag_group", "diagnosis",
        "in_balanced16",
    ]
    with manifest_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Summary JSON
    tt_rows = [r for r in rows if r["split"] == "tt"]
    tt_diag = Counter(r["diag_group"] for r in tt_rows)
    tt_status = Counter(r["status"] for r in tt_rows)
    summary = {
        "source_cs433_dir": str(cs433_dir),
        "audio_dir": str(audio_dir),
        "manifest_path": str(manifest_out),
        "split_audio_root": str(split_out),
        "file_counts": dict(file_counts),
        "speaker_counts": spk_counts,
        "single_utterance_speakers": single_utt_spks,
        "tt_status_counts": dict(tt_status),
        "tt_diag_group_counts": dict(sorted(tt_diag.items())),
        "balanced16": {
            "total_speakers": len(BALANCED16_SET),
            "total_utterances": len(bal_rows),
            "speakers_by_cell": {f"{k[0]}_{k[1]}": v for k, v in BALANCED16_SPEAKERS.items()},
        },
        "wavlm_cache_verified": wavlm_cache_ok,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[done] manifest -> {manifest_out} (total={len(rows)})")
    print(f"[done] split    -> {split_out} (files={dict(file_counts)}, spks={spk_counts})")
    print(f"[done] balanced16: 16 speakers / 96 utterances (4M+4F healthy vs 4M+4F pathological)")
    print(f"[info] single-utterance speakers: {single_utt_spks}")
    print(f"[done] summary  -> {summary_out}")


if __name__ == "__main__":
    main()
