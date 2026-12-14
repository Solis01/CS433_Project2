"""
EXP 01 - Pretrained baseline (B1)

Frozen WSJ0-ChiME3 NCSN++M, denoiser-only, on the PVQD test split.
No training, no parameter updates. Single forward pass per utterance.

python scripts/exp01_enhance.py \
    --ckpt checkpoints/wsj0_chime3_ncsnppm.ckpt \
    --manifest datasets/pvqd_manifest.csv \
    --test_dir datasets/pvqd_split/audio/tt/noisy \
    --enhanced_dir outputs/exp01_pretrained/tt \
    --split tt
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
import torchaudio

from sgmse.model import DiscriminativeModel

SR = 16000


def build_model(ckpt: str, device: torch.device) -> DiscriminativeModel:
    """Same loading recipe as smoke_ncsnpp.py (known to work on this repo)."""
    model = DiscriminativeModel.load_from_checkpoint(
        ckpt,
        map_location="cpu",
        base_dir=".",
        batch_size=1,
        num_workers=0,
        num_eval_files=0,
        lr=1e-5,
        strict=True,
    )
    model.eval(no_ema=False)   # swap EMA weights into the network (paper eval mode)
    return model.to(device)


@torch.no_grad()
def enhance(model, y: torch.Tensor, chunk_s: float = 0.0, overlap: float = 0.5) -> torch.Tensor:
    """y: (1, T) mono float32 on CPU -> (1, T). chunk_s=0 -> whole utterance."""
    T = y.size(1)
    if chunk_s <= 0 or T <= int(chunk_s * SR):
        return model.enhance(y).reshape(1, -1).float().cpu()

    n = int(chunk_s * SR)
    step = max(1, int(n * (1.0 - overlap)))
    win = torch.hann_window(n, periodic=False).clamp_min(1e-3)
    out, wsum = torch.zeros(T), torch.zeros(T)

    for start in range(0, T, step):
        end = min(start + n, T)
        seg = y[:, start:end]
        L = seg.size(1)
        if L < n:
            seg = torch.nn.functional.pad(seg, (0, n - L))
        est = model.enhance(seg).reshape(-1).float().cpu()[:L]
        out[start:end] += est * win[:L]
        wsum[start:end] += win[:L]

    return (out / wsum.clamp_min(1e-8)).reshape(1, -1)


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--test_dir", default=None,
                    help="default: datasets/pvqd_split/audio/<split>/noisy")
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--limit", type=int, default=0,
                    help=">0: only N evenly spaced utterances (smoke test)")
    ap.add_argument("--skip_existing", action="store_true", help="resume a killed run")
    ap.add_argument("--chunk", type=float, default=0.0,
                    help="chunk length in seconds (0 = whole utterance; use 4.0 if OOM)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    test_dir = Path(args.test_dir) if args.test_dir else Path(f"datasets/pvqd_split/audio/{args.split}/noisy")
    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"No rows with split={args.split} in {args.manifest}")

    missing = [r["filename"] for r in rows if not (test_dir / r["filename"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} files missing in {test_dir}, e.g. {missing[:3]}")
    print(f"[data] {len(rows)} '{args.split}' utterances in {test_dir}")

    if args.limit and args.limit < len(rows):
        idx = np.linspace(0, len(rows) - 1, args.limit).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]
        print(f"[data] smoke mode -> {len(rows)} utterances: "
              f"{sorted({r['noise_type'] for r in rows})}")

    model = build_model(args.ckpt, device)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] DiscriminativeModel, {n_par:.2f} M params, device={device}")

    log, n_len_mismatch, t_all = [], 0, time.time()
    for i, r in enumerate(rows, 1):
        src, dst = test_dir / r["filename"], out_dir / r["filename"]
        if args.skip_existing and dst.is_file():
            continue

        y, sr = torchaudio.load(str(src))
        assert sr == SR, f"{src.name}: sr={sr}, expected {SR}"
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()

        # reference length check (clean vs noisy)
        try:
            if sf.info(str(Path(r["clean_path"]))).frames != y.size(1):
                n_len_mismatch += 1
        except Exception:
            pass

        t0 = time.time()
        x_hat = enhance(model, y, chunk_s=args.chunk)
        dt = time.time() - t0

        assert torch.isfinite(x_hat).all(), f"{src.name}: non-finite output"
        if x_hat.size(1) != y.size(1):   # defensive, enhance() should already match
            pad = y.size(1) - x_hat.size(1)
            x_hat = (torch.nn.functional.pad(x_hat, (0, pad)) if pad > 0
                     else x_hat[:, : y.size(1)])

        peak = float(x_hat.abs().max())
        clipped = int((x_hat.abs() > 1.0).sum())
        torchaudio.save(str(dst), x_hat.clamp(-1.0, 1.0), SR)

        log.append(dict(filename=r["filename"], noise_type=r["noise_type"],
                        snr_db=r["snr_db"], in_len=y.size(1), out_len=x_hat.size(1),
                        sr=SR, peak=f"{peak:.4f}", clipped=clipped, seconds=f"{dt:.3f}"))
        print(f"[{i:3d}/{len(rows)}] {r['filename']}  {y.size(1)/SR:5.2f}s  "
              f"{dt:5.2f}s  peak={peak:.2f}  clip={clipped}")

    write_csv(out_dir.parent / f"{args.split}_enhance_log.csv", log)
    print(f"\n[done] {len(log)} files -> {out_dir}")
    if n_len_mismatch:
        print(f"[warn] {n_len_mismatch} utterances where clean/noisy lengths differ")
    print(f"[done] wall time {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()