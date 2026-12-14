"""Score StoRM checkpoints on the fixed PVQD split or a named external test manifest."""

import argparse
import csv
import hashlib
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean
import sys

from data.prepare_training_data import SPLITS, read_split


METRICS = ("pesqc2", "estoi", "si_sdr", "fwssnr")
SAMPLE_RATE = 16000


def summarize(rows, metrics=METRICS, allow_empty_groups=False):
    groups = {
        "all": rows,
        "healthy": [row for row in rows if row["diag_group"] == "healthy"],
        "pathological": [row for row in rows if row["diag_group"] != "healthy"],
    }
    summary = {}
    for name, members in groups.items():
        if not members:
            if allow_empty_groups and name != "all":
                continue
            raise ValueError(f"No utterances for evaluation group: {name}")
        summary[name] = {
            "utterances": len(members),
            "speakers": len({r["speaker_id"] for r in members}),
            "noisy": {metric: mean(r[f"noisy_{metric}"] for r in members) for metric in metrics},
            "enhanced": {metric: mean(r[f"enhanced_{metric}"] for r in members) for metric in metrics},
        }
    return summary


def select_checkpoint(candidates, baseline):
    baseline_healthy = baseline["groups"]["healthy"]["enhanced"]["si_sdr"]
    comparisons = []
    for candidate in candidates:
        healthy = candidate["groups"]["healthy"]["enhanced"]["si_sdr"]
        pathological = candidate["groups"]["pathological"]["enhanced"]["si_sdr"]
        margin = healthy - baseline_healthy
        comparisons.append({
            "checkpoint": candidate["checkpoint"],
            "weights": candidate["weights"],
            "healthy_change_db": margin,
            "pathological_si_sdr_db": pathological,
            "eligible": healthy >= baseline_healthy - 0.5,
        })
    eligible = [row for row in comparisons if row["eligible"]]
    best = max(eligible, key=lambda row: (row["pathological_si_sdr_db"], row["healthy_change_db"]), default=None)
    return {
        "baseline_checkpoint": baseline["checkpoint"],
        "max_healthy_drop_db": 0.5,
        "selected": best["checkpoint"] if best else None,
        "selected_weights": best["weights"] if best else None,
        "candidates": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared StoRM tr/cv/tt directory, or external clean/noisy parent")
    split_source = parser.add_mutually_exclusive_group(required=True)
    split_source.add_argument("--split-dir", type=Path, help="Directory containing the official PVQD CSVs")
    split_source.add_argument("--external-test-manifest", type=Path, help="Fixed external test CSV; score frozen models only")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--checkpoint", type=Path, nargs="+")
    checkpoints.add_argument("--checkpoint-dir", type=Path, help="Discover checkpoint files when the job starts")
    parser.add_argument("--expect-checkpoints", type=int, help="Fail if the number of saved epochs differs")
    parser.add_argument("--weights", choices=("ema", "raw", "both"), default="ema")
    parser.add_argument("--selection-metrics", action="store_true", help="Score SI-SDR and eSTOI only")
    parser.add_argument("--out-dir", type=Path, required=True, help="New evaluation output directory")
    parser.add_argument("--baseline-summary", type=Path, help="E0 summary.json for full-validation checkpoint selection")
    parser.add_argument("--smoke", action="store_true", help="Run the real scoring pipeline on the first validation utterance")
    args = parser.parse_args()
    files = args.checkpoint or sorted(args.checkpoint_dir.glob("*.ckpt"))
    paths = [path.resolve(strict=True) for path in files]
    if not paths or (args.expect_checkpoints is not None and len(paths) != args.expect_checkpoints):
        parser.error(f"Expected {args.expect_checkpoints or 'one or more'} checkpoints, found {len(paths)}.")
    modes = ("ema", "raw") if args.weights == "both" else (args.weights,)
    metrics = ("estoi", "si_sdr") if args.selection_metrics else METRICS
    if len({path.stem for path in paths}) != len(paths):
        parser.error("Checkpoint filenames must be unique within an evaluation run.")
    if args.smoke and (args.split != "val" or len(paths) != 1 or args.baseline_summary):
        parser.error("--smoke uses one checkpoint on validation without checkpoint selection.")
    if args.baseline_summary and args.split != "val":
        parser.error("Checkpoint selection uses only validation scores.")

    external = args.external_test_manifest is not None
    if external:
        if args.split != "test" or args.baseline_summary:
            parser.error("An external test manifest is for frozen test scoring only.")
        csv_path = args.external_test_manifest
        audio = args.data_dir
    else:
        csv_path = args.split_dir / f"pvqd_chime_{args.split}.csv"
        split_folder, expected = SPLITS[args.split]
        audio = args.data_dir / split_folder

    rows = read_split(csv_path)
    split_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if not external and len(rows) != expected:
        raise ValueError(f"{args.split}: expected {expected} CSV rows, got {len(rows)}")
    if args.smoke:
        rows = rows[:1]
    for row in rows:
        for signal in ("clean", "noisy"):
            file = audio / signal / row["filename"]
            if not file.is_file():
                raise FileNotFoundError(file)

    baseline = None
    if args.baseline_summary:
        baseline = json.loads(args.baseline_summary.read_text())
        if baseline.get("smoke") or (baseline["split_sha256"], baseline["split"], baseline["weights"]) != (split_sha256, "val", "ema"):
            raise ValueError("E0 must use EMA scoring and the identical validation CSV.")

    os.environ.setdefault("STORM_NATIVE_OPS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "storm"))
    import numpy as np
    import soundfile as sf
    import torch
    from pystoi import stoi

    if external:
        from scipy.signal import resample_poly

    if not args.selection_metrics:
        from pesqc2 import pesq
        from pysepm import fwSNRseg

    from sgmse.model import DiscriminativeModel
    from sgmse.util.other import si_sdr

    if not torch.cuda.is_available():
        raise RuntimeError("StoRM inference requires an allocated CUDA GPU.")

    def read_audio(path):
        signal, sample_rate = sf.read(path, dtype="float32")
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
            raise ValueError(f"Expected a nonempty, finite mono WAV: {path}")
        if sample_rate == SAMPLE_RATE:
            return signal
        if external and sample_rate == 3 * SAMPLE_RATE:
            return resample_poly(signal, 1, 3).astype(np.float32, copy=False)
        raise ValueError(f"Unsupported sample rate {sample_rate} Hz: {path}")

    def score(clean, estimate):
        if clean.shape != estimate.shape or not np.isfinite(estimate).all():
            raise ValueError("Estimate must have the same length as the reference and contain finite samples.")
        scores = {
            "estoi": float(stoi(clean, estimate, SAMPLE_RATE, extended=True)),
            "si_sdr": float(si_sdr(clean, estimate)),
        }
        if not args.selection_metrics:
            scores["pesqc2"] = float(pesq(SAMPLE_RATE, clean, estimate, "wb"))
            scores["fwssnr"] = float(fwSNRseg(clean, estimate, SAMPLE_RATE))
        if not all(isfinite(value) for value in scores.values()):
            raise ValueError("A metric returned a non-finite score.")
        return scores

    args.out_dir.mkdir(parents=True, exist_ok=False)
    noisy_scores = {}
    candidates = []
    for weights, path in product(modes, paths):
        model = DiscriminativeModel.load_from_checkpoint(
            str(path), map_location="cpu", base_dir="", batch_size=1, num_workers=0,
        )
        if weights == "ema" and model._error_loading_ema:
            raise ValueError(f"Checkpoint has no EMA state: {path}")
        model.eval(no_ema=weights == "raw")
        model.cuda()

        results = []
        for row in rows:
            name = row["filename"]
            try:
                clean = read_audio(audio / "clean" / name)
                noisy = read_audio(audio / "noisy" / name)
                if name not in noisy_scores:
                    noisy_scores[name] = score(clean, noisy)
                enhanced = model.enhance(torch.from_numpy(noisy).unsqueeze(0)).cpu().numpy()
                result = {field: row[field] for field in ("filename", "speaker_id", "diag_group")}
                for label, values in (("noisy", noisy_scores[name]), ("enhanced", score(clean, enhanced))):
                    result.update({f"{label}_{metric}": value for metric, value in values.items()})
                results.append(result)
            except (ValueError, RuntimeError) as error:
                raise RuntimeError(f"Scoring failed for {path.name}, sample {name}: {error}") from error
        del model

        summary = {
            "checkpoint": str(path),
            "split": args.split,
            "external_manifest": csv_path.name if external else None,
            "split_sha256": split_sha256,
            "weights": weights,
            "smoke": args.smoke,
        }
        if args.smoke:
            summary["sample"] = results[0]
            print(json.dumps(summary["sample"], allow_nan=False))
        else:
            summary["groups"] = summarize(results, metrics, allow_empty_groups=external)
        mode_dir = args.out_dir / weights if len(modes) > 1 else args.out_dir
        target = mode_dir / path.stem
        target.mkdir(parents=True)
        with (target / "scores.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        candidates.append(summary)
        print(f"{path.name}: scored {len(results)} utterances in {target}")

    if baseline is not None:
        selection = select_checkpoint(candidates, baseline)
        (args.out_dir / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
        print(f"Selected checkpoint: {selection['selected']} ({selection['selected_weights']})")


if __name__ == "__main__":
    main()
