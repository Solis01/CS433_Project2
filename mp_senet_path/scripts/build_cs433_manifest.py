"""
Build the CS433_Project2 (seed=433) PVQD-CHiME manifest locally inside mp_senet_path/data_cs433/.

Reads the shared repo split CSVs (`../data/splits/pvqd_chime/pvqd_chime_{train,val,test}.csv`
and `../results/analysis/balanced16/balanced16_files.csv`) and links directly to the
16 kHz PVQD-CHiME audio folder without copying any WAV files.

Usage:
    python scripts/build_cs433_manifest.py \
        --pvqd_audio_dir /path/to/pvqd_enh_chime_original/audio/tt
"""

import argparse
import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_SPLITS_DIR = REPO_ROOT / "data" / "splits" / "pvqd_chime"
DEFAULT_BALANCED16_FILES = (
    REPO_ROOT / "results" / "analysis" / "balanced16" / "balanced16_files.csv"
)
DEFAULT_AUDIO_DIR = Path(
    os.environ.get(
        "PVQD_AUDIO_DIR",
        str(REPO_ROOT / "moe_lora_storm" / "datasets" / "pvqd_enh_chime_original" / "audio" / "tt"),
    )
)
DEFAULT_OUT_MANIFEST = PROJECT_ROOT / "data_cs433" / "pvqd_manifest_cs433.csv"

SPLIT_MAP = {
    "train": "tr",
    "val": "cv",
    "test": "tt",
}
NOISE_SNR_RE = re.compile(r"_noise=(BUS|CAF|PED|STR)_snr=(-?\d+(?:\.\d+)?)\.wav$")


def main():
    ap = argparse.ArgumentParser(description="Build local PVQD-CHiME CS433 (seed=433) manifest")
    ap.add_argument("--splits_dir", type=Path, default=DEFAULT_SPLITS_DIR)
    ap.add_argument("--balanced16_files", type=Path, default=DEFAULT_BALANCED16_FILES)
    ap.add_argument(
        "--pvqd_audio_dir",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help="Directory containing clean/ and noisy/ 16 kHz PVQD-CHiME WAVs",
    )
    ap.add_argument("--out_manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    args = ap.parse_args()

    clean_dir = args.pvqd_audio_dir.resolve() / "clean"
    noisy_dir = args.pvqd_audio_dir.resolve() / "noisy"
    if not clean_dir.is_dir() or not noisy_dir.is_dir():
        raise SystemExit(
            f"Expected clean/ and noisy/ under {args.pvqd_audio_dir}. "
            "Pass --pvqd_audio_dir /path/to/pvqd_enh_chime/audio/tt"
        )

    with args.balanced16_files.open("r", newline="", encoding="utf-8") as f:
        b16_fns = {r["filename"].strip() for r in csv.DictReader(f)}
    assert len(b16_fns) == 96, f"Expected 96 filenames in balanced16_files.csv, got {len(b16_fns)}"

    out_rows = []
    seen_fns = set()
    spks_by_split = defaultdict(set)
    cnt_by_split = Counter()
    b16_cells = defaultdict(set)

    for cs_sp, our_sp in SPLIT_MAP.items():
        cs_csv = args.splits_dir / f"pvqd_chime_{cs_sp}.csv"
        with cs_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = r["filename"].strip()
                assert fn not in seen_fns, f"Duplicate filename {fn} across CS433 splits"
                seen_fns.add(fn)

                m = NOISE_SNR_RE.search(fn)
                if not m:
                    raise ValueError(f"Unexpected PVQD-CHiME filename format: {fn}")
                noise_type, snr_str = m.groups()
                spk_upper = fn.split("_")[0].strip().upper()
                assert spk_upper == r["speaker_id"].strip().upper(), (
                    f"Speaker mismatch for {fn}: filename={spk_upper} vs csv={r['speaker_id']}"
                )

                clean_p = clean_dir / fn
                noisy_p = noisy_dir / fn
                assert clean_p.is_file(), f"Missing clean WAV: {clean_p}"
                assert noisy_p.is_file(), f"Missing noisy WAV: {noisy_p}"

                diag_group = r["diag_group"].strip()
                status = "healthy" if diag_group == "healthy" else "pathological"
                gender = r["gender"].strip().upper()
                assert gender in ("M", "F"), f"Unexpected gender {gender} for {fn}"
                in_b16 = 1 if fn in b16_fns else 0
                if in_b16:
                    assert our_sp == "tt", f"balanced16 file {fn} is in split={our_sp}, expected tt!"
                    b16_cells[(status, gender)].add(spk_upper)

                spks_by_split[our_sp].add(spk_upper)
                cnt_by_split[our_sp] += 1

                out_rows.append(
                    {
                        "sample_id": Path(fn).stem,
                        "speaker_id": spk_upper,
                        "noise_type": noise_type,
                        "snr_db": str(float(snr_str)),
                        "filename": fn,
                        "split": our_sp,
                        "clean_path": str(clean_p),
                        "noisy_path": str(noisy_p),
                        "status": status,
                        "gender": gender,
                        "diag_group": diag_group,
                        "diagnosis": r["diagnosis"].strip(),
                        "in_balanced16": str(in_b16),
                    }
                )

    assert len(out_rows) == 1763, f"Expected 1763 rows, got {len(out_rows)}"
    assert cnt_by_split["tr"] == 1230 and len(spks_by_split["tr"]) == 206
    assert cnt_by_split["cv"] == 269 and len(spks_by_split["cv"]) == 45
    assert cnt_by_split["tt"] == 264 and len(spks_by_split["tt"]) == 45

    assert spks_by_split["tr"].isdisjoint(spks_by_split["cv"]), "Speaker overlap tr <-> cv!"
    assert spks_by_split["tr"].isdisjoint(spks_by_split["tt"]), "Speaker overlap tr <-> tt!"
    assert spks_by_split["cv"].isdisjoint(spks_by_split["tt"]), "Speaker overlap cv <-> tt!"

    for st in ("healthy", "pathological"):
        for g in ("M", "F"):
            assert len(b16_cells[(st, g)]) == 4
    assert sum(int(r["in_balanced16"]) for r in out_rows) == 96

    order = {"tr": 0, "cv": 1, "tt": 2}
    out_rows.sort(key=lambda r: (order[r["split"]], r["filename"]))

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"[OK] Wrote {args.out_manifest} ({len(out_rows)} rows)")
    for sp in ("tr", "cv", "tt"):
        sub = [r for r in out_rows if r["split"] == sp]
        n_h = sum(1 for r in sub if r["status"] == "healthy")
        n_p = sum(1 for r in sub if r["status"] == "pathological")
        sp_h = len({r["speaker_id"] for r in sub if r["status"] == "healthy"})
        sp_p = len({r["speaker_id"] for r in sub if r["status"] == "pathological"})
        print(
            f"  {sp}: {len(sub):4d} files / {len(spks_by_split[sp]):3d} spks "
            f"(Healthy: {n_h:3d} files / {sp_h:2d} spks | Pathological: {n_p:3d} files / {sp_p:3d} spks)"
        )
    print("  balanced16 in tt: 96 files (4 HM + 4 HF + 4 PM + 4 PF = 16 spks) verified OK!")


if __name__ == "__main__":
    main()
