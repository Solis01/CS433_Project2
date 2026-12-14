"""
Prepare 16 kHz VoiceBank-DEMAND (28-spk) from HuggingFace Parquet + official Edinburgh logfiles.

Outputs a wsj0-compatible directory tree (directly consumable by SpecsDataModule(format="wsj0"),
train_lora.py, and scripts/exp01_enhance.py) plus datasets/vbd_manifest.csv:

    datasets/vbd_16k/audio/
        tr/{clean,noisy}/*.wav   (26 speakers, 10,802 utts)
        cv/{clean,noisy}/*.wav   (2 speakers: p226, p287, 770 utts)
        tt/{clean,noisy}/*.wav   (2 speakers: p232, p257, 824 utts)
    datasets/vbd_manifest.csv

Run (via uv so .venv stays untouched):
    uv run --with pyarrow --with soundfile --with scipy python -u scripts/prepare_vbd_16k.py
"""

import argparse
import csv
import io
import math
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def parse_logfile(path: Path) -> Dict[str, Tuple[str, float]]:
    """Parse official Edinburgh log_trainset_28spk.txt / log_testset.txt."""
    meta: Dict[str, Tuple[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 3:
                raise ValueError(f"{path}:{line_no}: unexpected line: {line!r}")
            uid = Path(parts[0]).stem
            noise = parts[1].strip()
            snr = float(parts[2])
            meta[uid] = (noise, snr)
    return meta


def decode_and_ensure_16k(raw_bytes: bytes) -> Tuple[np.ndarray, int, bool]:
    """Decode WAV bytes to mono float32 at 16 kHz. Returns (audio, orig_sr, resampled)."""
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    resampled = False
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
        resampled = True
    return audio, int(sr), resampled


def process_one_item(task):
    """Worker to decode, verify, and write one (clean, noisy) pair."""
    uid, clean_bytes, noisy_bytes, split, noise, snr, out_audio_root = task
    speaker_id = uid.split("_")[0]
    filename = f"{uid}.wav"

    clean, sr_c, res_c = decode_and_ensure_16k(clean_bytes)
    noisy, sr_n, res_n = decode_and_ensure_16k(noisy_bytes)

    if not (np.isfinite(clean).all() and np.isfinite(noisy).all()):
        raise RuntimeError(f"{uid}: non-finite audio samples")

    len_mismatch = len(clean) != len(noisy)
    if len_mismatch:
        min_len = min(len(clean), len(noisy))
        clean = clean[:min_len]
        noisy = noisy[:min_len]

    clean_path = out_audio_root / split / "clean" / filename
    noisy_path = out_audio_root / split / "noisy" / filename

    sf.write(str(clean_path), clean, TARGET_SR, subtype="PCM_16")
    sf.write(str(noisy_path), noisy, TARGET_SR, subtype="PCM_16")

    row = {
        "sample_id": uid,
        "speaker_id": speaker_id,
        "noise_type": noise,
        "snr_db": f"{snr:g}",
        "filename": filename,
        "split": split,
        "clean_path": str(clean_path.resolve()),
        "noisy_path": str(noisy_path.resolve()),
    }
    return row, sr_c, sr_n, (res_c or res_n), len_mismatch


def export_parquet_files(
    parquet_files: List[Path],
    log_meta: Dict[str, Tuple[str, float]],
    is_test: bool,
    val_speakers: set,
    out_audio_root: Path,
    workers: int,
):
    rows = []
    sr_counts = Counter()
    n_resampled = 0
    n_len_mismatch = 0
    missing_log = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pq_path in parquet_files:
            pf = pq.ParquetFile(str(pq_path))
            print(f"[read] {pq_path.name} ({pf.metadata.num_rows} rows, {pf.num_row_groups} groups)")
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["id", "clean", "noisy"])
                ids = tbl.column("id").to_pylist()
                cleans = tbl.column("clean").to_pylist()
                noisys = tbl.column("noisy").to_pylist()

                tasks = []
                for raw_id, c_obj, n_obj in zip(ids, cleans, noisys):
                    uid = Path(str(raw_id)).stem
                    spk = uid.split("_")[0]
                    if uid not in log_meta:
                        missing_log.append(uid)
                        noise, snr = "unknown", float("nan")
                    else:
                        noise, snr = log_meta[uid]
                    split = "tt" if is_test else ("cv" if spk in val_speakers else "tr")
                    tasks.append((uid, c_obj["bytes"], n_obj["bytes"], split, noise, snr, out_audio_root))

                for row, sr_c, sr_n, did_res, did_mm in pool.map(process_one_item, tasks):
                    rows.append(row)
                    sr_counts[(sr_c, sr_n)] += 1
                    if did_res:
                        n_resampled += 1
                    if did_mm:
                        n_len_mismatch += 1

    return rows, sr_counts, n_resampled, n_len_mismatch, missing_log


def parse_args():
    ap = argparse.ArgumentParser(description="Export 16kHz VoiceBank-DEMAND from HF parquet + Edinburgh logfiles")
    ap.add_argument("--hf_dir", type=Path, default=Path("datasets/vbd_raw/hf_16k/data"))
    ap.add_argument("--log_dir", type=Path, default=Path("datasets/vbd_raw/logfiles"))
    ap.add_argument("--out_dir", type=Path, default=Path("datasets/vbd_16k"))
    ap.add_argument("--manifest", type=Path, default=Path("datasets/vbd_manifest.csv"))
    ap.add_argument("--val_speakers", type=str, default="p226,p287",
                    help="Comma-separated validation speakers carved from 28-spk train (StoRM/SGMSE+ standard)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="Overwrite existing out_dir / manifest")
    return ap.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    train_parquets = sorted(args.hf_dir.glob("train-*.parquet"))
    test_parquets = sorted(args.hf_dir.glob("test-*.parquet"))
    if not train_parquets or not test_parquets:
        raise SystemExit(f"Missing train/test parquet files under {args.hf_dir}")

    train_log_path = args.log_dir / "log_trainset_28spk.txt"
    test_log_path = args.log_dir / "log_testset.txt"
    for p in (train_log_path, test_log_path):
        if not p.is_file():
            raise SystemExit(f"Missing official logfile: {p}")

    out_audio_root = args.out_dir / "audio"
    if args.out_dir.exists() or args.manifest.exists():
        if not args.force:
            raise SystemExit(
                f"Refusing to overwrite existing {args.out_dir} or {args.manifest}; pass --force."
            )
        if args.out_dir.exists():
            shutil.rmtree(args.out_dir)

    for split in ("tr", "cv", "tt"):
        for kind in ("clean", "noisy"):
            (out_audio_root / split / kind).mkdir(parents=True, exist_ok=True)

    val_speakers = {s.strip() for s in args.val_speakers.split(",") if s.strip()}
    print(f"[cfg] val_speakers={sorted(val_speakers)}  workers={args.workers}  target_sr={TARGET_SR}")

    train_meta = parse_logfile(train_log_path)
    test_meta = parse_logfile(test_log_path)
    print(f"[log] train={len(train_meta)}  test={len(test_meta)}")

    tr_cv_rows, sr_tr, res_tr, mm_tr, miss_tr = export_parquet_files(
        train_parquets, train_meta, is_test=False, val_speakers=val_speakers,
        out_audio_root=out_audio_root, workers=args.workers,
    )
    tt_rows, sr_tt, res_tt, mm_tt, miss_tt = export_parquet_files(
        test_parquets, test_meta, is_test=True, val_speakers=val_speakers,
        out_audio_root=out_audio_root, workers=args.workers,
    )

    if miss_tr or miss_tt:
        raise RuntimeError(
            f"Unmatched IDs in logfiles: train={len(miss_tr)} ({miss_tr[:3]}), "
            f"test={len(miss_tt)} ({miss_tt[:3]})"
        )

    all_rows = tr_cv_rows + tt_rows
    all_rows.sort(key=lambda r: (r["split"], r["filename"]))

    # Strict speaker-disjointness assertion
    spks_by_split = {
        s: {r["speaker_id"] for r in all_rows if r["split"] == s}
        for s in ("tr", "cv", "tt")
    }
    assert spks_by_split["tr"].isdisjoint(spks_by_split["cv"]), "Speaker leak tr vs cv!"
    assert spks_by_split["tr"].isdisjoint(spks_by_split["tt"]), "Speaker leak tr vs tt!"
    assert spks_by_split["cv"].isdisjoint(spks_by_split["tt"]), "Speaker leak cv vs tt!"

    # Write manifest (identical column schema to datasets/pvqd_manifest.csv)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id", "speaker_id", "noise_type", "snr_db",
        "filename", "split", "clean_path", "noisy_path",
    ]
    with args.manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Summary report
    split_counts = Counter(r["split"] for r in all_rows)
    print("\n================ VBD-16k Export Summary ================")
    for s in ("tr", "cv", "tt"):
        sub = [r for r in all_rows if r["split"] == s]
        n_noises = len({r["noise_type"] for r in sub})
        snrs = sorted({float(r["snr_db"]) for r in sub})
        print(
            f"  {s:2s}: {split_counts[s]:6d} utts | {len(spks_by_split[s]):2d} spks | "
            f"{n_noises:2d} noises | SNRs={snrs}"
        )
    print(f"  total: {len(all_rows)} utts  (expected 12,396)")
    print(f"  orig (sr_clean, sr_noisy): train={dict(sr_tr)}  test={dict(sr_tt)}")
    print(f"  resampled={res_tr + res_tt}  len_trimmed={mm_tr + mm_tt}")
    print(f"  audio root -> {out_audio_root}")
    print(f"  manifest   -> {args.manifest}")
    print(f"  wall time  -> {(time.time() - t0):.1f}s")

    # Sanity-check one output WAV per split on disk
    for s in ("tr", "cv", "tt"):
        sample = next(r for r in all_rows if r["split"] == s)
        info_c = sf.info(sample["clean_path"])
        info_n = sf.info(sample["noisy_path"])
        assert info_c.samplerate == TARGET_SR and info_n.samplerate == TARGET_SR
        assert info_c.channels == 1 and info_n.channels == 1
        assert info_c.frames == info_n.frames
    print("[verify] Disk WAV header checks passed (16 kHz, mono, matched lengths).")


if __name__ == "__main__":
    main()
