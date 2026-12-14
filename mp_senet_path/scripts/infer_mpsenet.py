"""
Unified whole-utterance inference script for MP-SENet (official zero-shot & fine-tuned).

Usage:
    python scripts/infer_mpsenet.py \
        --ckpt vb \
        --dataset pvqd --split tt \
        --enhanced_dir outputs/stage0_zeroshot/vb/pvqd_tt \
        --max_files 0
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import SR, read_wav_16k, write_wav_16k
from src.model_wrapper import count_parameters, enhance_waveform, load_mpsenet
from src.paths import DATASET_MANIFESTS


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def select_rows(manifest_path: Path, split: str, max_files: int):
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"No rows with split={split!r} in {manifest_path}")
    if max_files > 0 and max_files < len(rows):
        idx = np.linspace(0, len(rows) - 1, max_files).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]
    return rows


def main():
    ap = argparse.ArgumentParser(description="MP-SENet whole-utterance inference")
    ap.add_argument(
        "--ckpt",
        required=True,
        help="Checkpoint path or shorthand ('vb' or 'dns')",
    )
    ap.add_argument("--config", default=None, help="Optional config.json override")
    ap.add_argument(
        "--dataset",
        default=None,
        choices=tuple(DATASET_MANIFESTS.keys()),
        help="Shorthand dataset key (resolves read-only storm manifest)",
    )
    ap.add_argument("--manifest", default=None, help="Explicit manifest CSV path")
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--enhanced_dir", required=True, help="Output WAV directory")
    ap.add_argument(
        "--max_files",
        type=int,
        default=0,
        help=">0: evenly sample N utterances (smoke mode)",
    )
    ap.add_argument(
        "--write_smoke_manifest",
        default=None,
        help="Optional path to write filtered manifest CSV for smoke evaluation",
    )
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args()

    if args.manifest:
        manifest_path = Path(args.manifest)
    elif args.dataset:
        manifest_path = DATASET_MANIFESTS[args.dataset]
    else:
        raise SystemExit("Must provide either --dataset or --manifest")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested --device cuda but no CUDA GPU is visible")

    rows = select_rows(manifest_path, args.split, args.max_files)
    print(
        f"[data] {len(rows)} '{args.split}' utterances from {manifest_path}"
        + (f" (smoke max_files={args.max_files})" if args.max_files > 0 else "")
    )

    if args.write_smoke_manifest:
        write_csv(Path(args.write_smoke_manifest), rows)
        print(f"[data] wrote filtered manifest -> {args.write_smoke_manifest}")

    model, h, _ = load_mpsenet(args.ckpt, config_path=args.config, device=device)
    model.eval()
    total_p, trainable_p = count_parameters(model)
    print(
        f"[model] MPNet loaded from {args.ckpt} | params={total_p/1e6:.3f}M "
        f"(trainable={trainable_p/1e6:.3f}M) | device={device}"
    )

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_rows = []
    n_len_mismatch = 0
    t_all = time.time()

    for i, r in enumerate(rows, 1):
        src = Path(r["noisy_path"])
        dst = out_dir / r["filename"]
        if args.skip_existing and dst.is_file():
            continue

        noisy_np = read_wav_16k(src)
        t_orig = int(noisy_np.shape[0])

        try:
            clean_frames = sf.info(r["clean_path"]).frames
            if clean_frames != t_orig:
                n_len_mismatch += 1
        except Exception:
            pass

        t0 = time.time()
        est = enhance_waveform(model, torch.from_numpy(noisy_np), h, device=device)
        dt = time.time() - t0

        assert est.shape[0] == t_orig, f"{r['filename']}: out len {est.shape[0]} != {t_orig}"
        assert torch.isfinite(est).all(), f"{r['filename']}: non-finite enhanced output"

        peak, n_clip = write_wav_16k(dst, est, subtype="PCM_16")
        log_rows.append(
            dict(
                filename=r["filename"],
                noise_type=r["noise_type"],
                snr_db=r["snr_db"],
                in_len=t_orig,
                out_len=int(est.shape[0]),
                sr=SR,
                peak=f"{peak:.4f}",
                clipped=n_clip,
                seconds=f"{dt:.4f}",
            )
        )
        if i <= 5 or i % 50 == 0 or i == len(rows):
            print(
                f"  [{i:4d}/{len(rows)}] {r['filename']}  {t_orig/SR:4.2f}s  "
                f"{dt*1000:5.1f}ms  peak={peak:.2f}  clip={n_clip}"
            )

    write_csv(out_dir.parent / f"{out_dir.name}_infer_log.csv", log_rows)
    elapsed = time.time() - t_all
    print(f"[done] {len(log_rows)} files -> {out_dir} in {elapsed:.1f}s")
    if n_len_mismatch:
        print(f"[warn] {n_len_mismatch} utterances had clean/noisy frame length mismatch")


if __name__ == "__main__":
    main()
