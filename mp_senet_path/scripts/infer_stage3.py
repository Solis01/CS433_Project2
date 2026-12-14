"""
Stage 3 Whole-Utterance Inference Script for Voice-Conditioned MP-SENet (FiLM).

Supports:
  - --enroll_mode blind      : Mode 3A or Mode 3B blind fallback (no enrollment audio)
  - --enroll_mode matched    : Mode 3B clinical 2-3s same-speaker different-sentence clean ref
  - --enroll_mode mismatched : Mode 3B causal ablation with a strictly different speaker's ref
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_mpsenet import select_rows, write_csv
from src.audio_utils import SR, read_wav_16k, write_wav_16k
from src.datasets import load_manifest_rows
from src.enroll_dataset import build_deterministic_eval_enroll_map, extract_sentence_id
from src.model_wrapper import count_parameters
from src.paths import DATASET_MANIFESTS
from src.voice_probe import enhance_waveform_conditioned, load_voice_conditioned_mpnet


def main():
    ap = argparse.ArgumentParser(description="Stage 3 Voice-Conditioned MP-SENet Inference")
    ap.add_argument("--ckpt", required=True, help="Path to Stage 3 checkpoint (.pt)")
    ap.add_argument(
        "--dataset", default=None, choices=tuple(DATASET_MANIFESTS.keys())
    )
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument(
        "--enroll_mode",
        default="matched",
        choices=("blind", "matched", "mismatched"),
    )
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--write_smoke_manifest", default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args()

    if args.manifest:
        manifest_path = Path(args.manifest)
    elif args.dataset:
        manifest_path = DATASET_MANIFESTS[args.dataset]
    else:
        raise SystemExit("Must provide either --dataset or --manifest")

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested --device cuda but no CUDA GPU is visible")

    # Build deterministic enrollment map on the FULL split first (so smoke subset still
    # gets valid different-sentence same-speaker references!)
    full_rows = load_manifest_rows(manifest_path, args.split)
    rows = select_rows(manifest_path, args.split, args.max_files)

    model, h, _ = load_voice_conditioned_mpnet(args.ckpt, device=device)
    model.eval()
    eff_mode = "blind" if model.mode == "blind" else args.enroll_mode
    enroll_map = build_deterministic_eval_enroll_map(
        full_rows, enroll_mode=eff_mode, seed=args.seed
    )

    tot_p, _ = count_parameters(model)
    print(
        f"[stage3-infer] ckpt={args.ckpt} | model.mode={model.mode} | "
        f"enroll_mode={eff_mode} | params={tot_p/1e6:.3f}M | n={len(rows)} | device={device}"
    )

    if args.write_smoke_manifest:
        write_csv(Path(args.write_smoke_manifest), rows)
        print(f"[data] wrote filtered manifest -> {args.write_smoke_manifest}")

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_cache: Dict[str, np.ndarray] = {}
    log_rows = []
    n_enrolled = 0
    t_all = time.time()

    for i, r in enumerate(rows, 1):
        src = Path(r["noisy_path"])
        dst = out_dir / r["filename"]
        if args.skip_existing and dst.is_file():
            continue

        noisy_np = read_wav_16k(src)
        t_orig = int(noisy_np.shape[0])

        enroll_row = enroll_map.get(r["filename"])
        enroll_1d = None
        enroll_fn = ""
        enroll_spk = ""
        if enroll_row is not None:
            enroll_fn = enroll_row["filename"]
            enroll_spk = enroll_row["speaker_id"]
            if eff_mode == "matched":
                assert enroll_spk == r["speaker_id"]
                assert enroll_fn != r["filename"]
                assert extract_sentence_id(enroll_fn) != extract_sentence_id(r["filename"])
            elif eff_mode == "mismatched":
                assert enroll_spk != r["speaker_id"]

            if enroll_fn not in clean_cache:
                clean_cache[enroll_fn] = read_wav_16k(enroll_row["clean_path"])
            enroll_1d = torch.from_numpy(clean_cache[enroll_fn])
            n_enrolled += 1

        t0 = time.time()
        est = enhance_waveform_conditioned(
            model, torch.from_numpy(noisy_np), h, device=device, enroll_1d=enroll_1d
        )
        dt = time.time() - t0

        assert est.shape[0] == t_orig, f"{r['filename']}: out len {est.shape[0]} != {t_orig}"
        assert torch.isfinite(est).all(), f"{r['filename']}: non-finite output"

        peak, n_clip = write_wav_16k(dst, est, subtype="PCM_16")
        log_rows.append(
            dict(
                filename=r["filename"],
                speaker_id=r["speaker_id"],
                enroll_mode=eff_mode,
                enroll_filename=enroll_fn,
                enroll_speaker=enroll_spk,
                noise_type=r["noise_type"],
                snr_db=r["snr_db"],
                in_len=t_orig,
                out_len=int(est.shape[0]),
                peak=f"{peak:.4f}",
                clipped=n_clip,
                seconds=f"{dt:.4f}",
            )
        )
        if i <= 5 or i % 50 == 0 or i == len(rows):
            print(
                f"  [{i:4d}/{len(rows)}] {r['filename']} (ref={enroll_fn or 'BLIND'})  "
                f"{t_orig/SR:4.2f}s  {dt*1000:5.1f}ms  peak={peak:.2f}"
            )

    write_csv(out_dir.parent / f"{out_dir.name}_infer_log.csv", log_rows)
    print(
        f"[done] {len(log_rows)} files ({n_enrolled} enrolled) -> {out_dir} "
        f"in {time.time()-t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
