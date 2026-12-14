"""Final PVQD–CHiME test table for the locked configurations, with speaker-level paired bootstrap CIs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

GROUPS = [("e1", "E1 FT"), ("e2", "E2 KD α=0.25"), ("e1b", "E1b L2-SP"), ("kd010", "KD α=0.10"),
          ("kd050", "KD α=0.50"), ("e2b", "E2b Healthy KD β=1"),
          ("kd010e2b", "α=0.10+β=1 (exploratory)")]
SEEDS = (433, 434, 435)
METRICS = ("pesqc2", "estoi", "si_sdr", "fwssnr")
SUBSETS = ("all", "healthy", "pathological")


def read_scores(directory):
    paths = list(directory.glob("**/scores.csv"))
    assert len(paths) == 1, directory
    with paths[0].open() as stream:
        rows = {row["filename"]: row for row in csv.DictReader(stream)}
    assert len(rows) == 264, directory
    return rows


def subset_of(row):
    return "healthy" if row["diag_group"] == "healthy" else "pathological"


def subset_mean(rows, subset, metric, prefix="enhanced"):
    values = [float(r[f"{prefix}_{metric}"]) for r in rows.values() if subset == "all" or subset_of(r) == subset]
    return mean(values)


def bootstrap(diff_by_file, rows, subset, rng, draws=1000):
    """Resample speakers with replacement; statistic = mean per-utterance difference."""
    by_speaker = defaultdict(list)
    for name, value in diff_by_file.items():
        if subset == "all" or subset_of(rows[name]) == subset:
            by_speaker[rows[name]["speaker_id"]].append(value)
    speakers = list(by_speaker)
    sums = np.array([sum(by_speaker[s]) for s in speakers])
    counts = np.array([len(by_speaker[s]) for s in speakers])
    picks = rng.integers(0, len(speakers), size=(draws, len(speakers)))
    stats = sums[picks].sum(1) / counts[picks].sum(1)
    point = sums.sum() / counts.sum()
    return point, np.percentile(stats, 2.5), np.percentile(stats, 97.5), len(speakers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_root", type=Path, help="Synced test batch with <group>-seed<seed>/ folders")
    parser.add_argument("e0_test", type=Path, help="E0 test folder (contains */scores.csv)")
    args = parser.parse_args()
    rng = np.random.default_rng(433)

    e0 = read_scores(args.e0_test)
    runs = {(k, s): read_scores(args.test_root / f"{k}-seed{s}") for k, _ in GROUPS for s in SEEDS}
    assert all(run.keys() == e0.keys() for run in runs.values())
    counts = {sub: sum(1 for r in e0.values() if sub == "all" or subset_of(r) == sub) for sub in SUBSETS}
    speakers = {sub: len({r["speaker_id"] for r in e0.values() if sub == "all" or subset_of(r) == sub}) for sub in SUBSETS}

    lines = ["# PVQD-CHiME test: Final Results for Locked Configurations", "",
             "Test: 264 clips / 45 speakers (Healthy 96 clips / 16 speakers, Pathological 168 clips / 29 speakers). "
             "Each method runs 3 seeds with PVQD val-selected checkpoints; values are cross-seed mean +- sample std.", ""]
    for sub in SUBSETS:
        lines += [f"## {sub.capitalize()} ({counts[sub]} clips / {speakers[sub]} speakers)", "",
                  "| Method | PESQC2 | eSTOI | SI-SDR (dB) | fwSSNR (dB) |", "| --- | ---: | ---: | ---: | ---: |"]
        lines.append("| Noisy | " + " | ".join(f"{subset_mean(e0, sub, m, 'noisy'):.3f}" for m in METRICS) + " |")
        lines.append("| E0 Teacher | " + " | ".join(f"{subset_mean(e0, sub, m):.3f}" for m in METRICS) + " |")
        for key, label in GROUPS:
            cells = []
            for m in METRICS:
                values = [subset_mean(runs[key, s], sub, m) for s in SEEDS]
                cells.append(f"{mean(values):.3f} ± {stdev(values):.3f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    def seed_avg(key, metric):
        return {n: mean(float(runs[key, s][n][f"enhanced_{metric}"]) for s in SEEDS) for n in e0}

    lines += ["## Paired Differences & 95% CIs (speaker-level bootstrap, 1,000 draws)", "",
              "Per-utterance scores are averaged over 3 seeds before subtraction; speakers are resampled with replacement.", "",
              "| Comparison | Subset | ΔSI-SDR (dB) [95% CI] | ΔeSTOI [95% CI] |", "| --- | --- | ---: | ---: |"]
    comparisons = [(k, "e1") for k, _ in GROUPS if k != "e1"] + [("e2b", "e2"), ("kd010e2b", "e2b"), ("e1", "e0"), ("e2b", "e0")]
    label = dict(GROUPS, e0="E0 Teacher")
    for key, ref in comparisons:
        for sub in ("pathological", "healthy"):
            cells = []
            for metric in ("si_sdr", "estoi"):
                a = seed_avg(key, metric)
                b = {n: float(e0[n][f"enhanced_{metric}"]) for n in e0} if ref == "e0" else seed_avg(ref, metric)
                point, low, high, _ = bootstrap({n: a[n] - b[n] for n in e0}, e0, sub, rng)
                digits = 3 if metric == "si_sdr" else 4
                cells.append(f"{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {label[key]} − {label[ref]} | {sub} | " + " | ".join(cells) + " |")

    lines += ["", "## Pathological Breakdown by Diagnosis Group (SI-SDR, dB, 3-seed mean)", ""]
    cats = sorted({r["diag_group"] for r in e0.values()} - {"healthy"})
    lines += ["| Category | Count | E0 | " + " | ".join(l for _, l in GROUPS) + " |",
              "| --- | ---: | ---: | " + " | ".join("---:" for _ in GROUPS) + " |"]
    for cat in cats:
        names = [n for n, r in e0.items() if r["diag_group"] == cat]
        row = [cat, str(len(names)), f"{mean(float(e0[n]['enhanced_si_sdr']) for n in names):.2f}"]
        for key, _ in GROUPS:
            avg = seed_avg(key, "si_sdr")
            row.append(f"{mean(avg[n] for n in names):.2f}")
        lines.append("| " + " | ".join(row) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
