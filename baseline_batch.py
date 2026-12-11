"""Run and score a small, fixed batch with StoRM's predictive denoiser."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys


def select_pairs(split_dir, limit):
    clean = {path.name for path in (split_dir / "clean").glob("*.wav")}
    noisy = {path.name for path in (split_dir / "noisy").glob("*.wav")}
    pairs = sorted(clean & noisy)
    print(
        f"clean={len(clean)} noisy={len(noisy)} paired={len(pairs)} "
        f"clean_only={len(clean - noisy)} noisy_only={len(noisy - clean)}",
        flush=True,
    )
    if not pairs:
        raise SystemExit(f"No same-name clean/noisy WAV pairs found in {split_dir}")
    count = min(limit, len(pairs))
    if count == 1:
        return pairs[:1]
    return [pairs[i * (len(pairs) - 1) // (count - 1)] for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if not Path("enhancement.py").is_file():
        parser.error("Run this script from the active StoRM repository directory.")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    split = args.split_dir.expanduser().resolve()
    run = args.run_dir.expanduser().resolve()
    if run.exists():
        parser.error(f"Choose a new --run-dir: {run} already exists.")
    names = select_pairs(split, args.limit)

    import numpy as np
    import soundfile as sf
    from pesq import pesq
    from pystoi import stoi

    def si_sdr(ref, est):
        ref = ref - ref.mean()
        est = est - est.mean()
        target = np.dot(est, ref) / (np.dot(ref, ref) + 1e-8) * ref
        error = est - target
        return 10 * np.log10((np.sum(target**2) + 1e-8) / (np.sum(error**2) + 1e-8))

    def read_mono(path):
        audio, sr = sf.read(path)
        if sr != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError(f"Expected finite 16 kHz mono audio: {path.name}")
        return audio

    subset = run / "noisy_subset"
    out = run / "enhanced"
    subset.mkdir(parents=True, exist_ok=False)
    out.mkdir()
    for name in names:
        (subset / name).symlink_to(split / "noisy" / name)
    subprocess.run(
        [sys.executable, "enhancement.py", "--mode", "denoiser-only",
         "--test_dir", str(subset), "--enhanced_dir", str(out),
         "--ckpt", str(checkpoint)],
        check=True,
    )

    headers = ["PESQ-WB", "eSTOI", "SI-SDR (dB)"]
    rows = []
    for name in names:
        ref = read_mono(split / "clean" / name)
        noisy = read_mono(split / "noisy" / name)
        enhanced = read_mono(out / name)
        if not ref.shape == noisy.shape == enhanced.shape:
            raise ValueError(f"Waveform shape mismatch: {name}")
        scores = [
            [pesq(16000, ref, signal, "wb"),
             stoi(ref, signal, 16000, extended=True), si_sdr(ref, signal)]
            for signal in (noisy, enhanced)
        ]
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite scores: {name}")
        rows.append(scores)

    array = np.asarray(rows)
    noisy_mean, enhanced_mean = array.mean(axis=0)
    with (run / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file"] + [f"{side} {metric}" for side in ("noisy", "enhanced") for metric in headers])
        for name, scores in zip(names, array):
            writer.writerow([name, *scores.ravel()])

    lines = [f"Checkpoint: {checkpoint.name}", f"Split: {split.name}",
             f"Scored: {len(names)} utterances", "Metric | Noisy | Enhanced | Delta"]
    for metric, before, after in zip(headers, noisy_mean, enhanced_mean):
        lines.append(f"{metric} | {before:.3f} | {after:.3f} | {after - before:+.3f}")
    summary = "\n".join(lines) + "\n"
    (run / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
