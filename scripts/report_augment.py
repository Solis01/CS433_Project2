"""Noise augmentation summary (A1 = FT + aug, A2 = E2b β=1 + aug) next to E1 and E2b.

Run from results/kuma: python3 ../../scripts/report_augment.py > augment-20261211/augment_summary.md
"""

import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from report_test import METRICS, SEEDS, SUBSETS, bootstrap, read_scores, subset_mean  # noqa: E402
from report_voicebank import load  # noqa: E402

GROUPS = [("e1", "E1 FT"), ("a1", "A1 FT + Aug"), ("e2b", "E2b β=1"), ("a2", "A2 β=1 + Aug")]
CU = Path("augment-20261211")
SNR_BINS = [(-6, -1), (-1, 4), (4, 9), (9, 14.01)]
VB = Path("vb-diagnostic-20261209.6YZFlt")
HO = Path("heldout-20261210/results")


def si_sdr(record):
    return record["groups"]["all"]["enhanced"]["si_sdr"]


def main():
    rng = np.random.default_rng(433)
    label = dict(GROUPS, e0="E0 Teacher")
    e0 = read_scores(Path("p0-20261209.kSc3D5/e0-test"))
    runs = {(k, s): read_scores(Path("test-20261210") / f"{k}-seed{s}") for k, _ in GROUPS for s in SEEDS}

    stats_md = CU / "augment_stats.md"
    stats_txt = stats_md.read_text().strip() if stats_md.is_file() else "_See `augment.csv` for dataset statistics._"
    lines = ["# Noise Data Augmentation Extension (Post-lock Exploratory)", "",
             "Each clean utterance in PVQD train is augmented with 3 additional noisy copies (seeds 4331/4332/4333), totaling 4,920 pairs. "
             "Noise segments are extracted from PVQD train residuals (noisy - clean; excluding 73 clipped files, pool of 1,157 segments; never using the utterance's own noise) "
             "and mixed following StoRM create_data.py (uniform across 4 CHiME noise types, random crop, SNR ~ U[-6, 14], power scaling, PCM_16 output). "
             "Total training steps match E1/E2b (5 pseudo-epochs of 308 steps, sampling without replacement across pseudo-epochs); "
             "A2 uses the same healthy KD batch as E2b (unaugmented). Checkpoint selection uses PVQD val only.", "",
             "## Augmented Dataset Statistics", "", stats_txt, "",
             "## Actual Sampling (train_list.jsonl, seed 433)", "",
             "| Method | Pseudo-epoch | Samples | Unique | Original (aug0) |", "| --- | ---: | ---: | ---: | ---: |"]
    for key in ("a1", "a2"):
        for line in (CU / f"{key}-seed433" / "train_list.jsonl").read_text().splitlines():
            r = json.loads(line)
            lines.append(f"| {label[key]} | {r['epoch'] + 1} | {r['samples']} | {r['unique']} | {r['original']} |")
    lines.append("")

    for sub in SUBSETS:
        lines += [f"## PVQD test · {sub.capitalize()}", "",
                  "| Method | PESQC2 | eSTOI | SI-SDR (dB) | fwSSNR (dB) |", "| --- | ---: | ---: | ---: | ---: |",
                  "| E0 Teacher | " + " | ".join(f"{subset_mean(e0, sub, m):.3f}" for m in METRICS) + " |"]
        for key, name in GROUPS:
            cells = [[subset_mean(runs[key, s], sub, m) for s in SEEDS] for m in METRICS]
            lines.append(f"| {name} | " + " | ".join(f"{mean(v):.3f} ± {stdev(v):.3f}" for v in cells) + " |")
        lines.append("")

    def seed_avg(key, metric):
        return {n: mean(float(runs[key, s][n][f"enhanced_{metric}"]) for s in SEEDS) for n in e0}

    lines += ["## Paired Differences & 95% CIs (speaker-level bootstrap, 1,000 draws)", "",
              "| Comparison | Subset | ΔSI-SDR (dB) [95% CI] | ΔeSTOI [95% CI] |", "| --- | --- | ---: | ---: |"]
    for key, ref in (("a1", "e1"), ("a2", "e2b"), ("a2", "e1")):
        for sub in ("pathological", "healthy"):
            cells = []
            for metric, digits in (("si_sdr", 3), ("estoi", 4)):
                a, b = seed_avg(key, metric), seed_avg(ref, metric)
                point, low, high, _ = bootstrap({n: a[n] - b[n] for n in e0}, e0, sub, rng)
                cells.append(f"{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {label[key]} − {label[ref]} | {sub} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## Pathological / Healthy Gap (Healthy SI-SDR - Pathological SI-SDR, dB, PVQD test)", "",
              "| Method | Gap (3-seed mean +- std) |", "| --- | ---: |",
              f"| E0 Teacher | {subset_mean(e0, 'healthy', 'si_sdr') - subset_mean(e0, 'pathological', 'si_sdr'):.2f} |"]
    for key, name in GROUPS:
        gaps = [subset_mean(runs[key, s], "healthy", "si_sdr") - subset_mean(runs[key, s], "pathological", "si_sdr")
                for s in SEEDS]
        lines.append(f"| {name} | {mean(gaps):.2f} ± {stdev(gaps):.2f} |")
    lines.append("")

    def external(title, e0_record, path_of, n):
        lines.extend([f"## {title}: SI-SDR Δ E0 (E0 = {si_sdr(e0_record):.3f} dB)", "",
                      "| Method | seed 433 | seed 434 | seed 435 | Mean +- std |", "| --- | ---: | ---: | ---: | ---: |"])
        for key, name in GROUPS:
            values = [si_sdr(load(path_of(key, s), n)) - si_sdr(e0_record) for s in SEEDS]
            lines.append(f"| {name} | " + " | ".join(f"{v:+.3f}" for v in values) + f" | {mean(values):+.3f} ± {stdev(values):.3f} |")
        lines.append("")

    external("VB test (824 pairs)", load(VB / "e0"), lambda k, s: VB / k if (k, s) == ("e1", 433)
             else VB / "replication-20261210" / f"{k}-seed{s}", 824)
    external("Held-out LibriSpeech + WHAM! (796 pairs)", load(HO / "e0", 796), lambda k, s: HO / f"{k}-seed{s}", 796)

    vbdev_e0 = load(Path("e2b-20261210/vbdev/e0"), 770)
    lines += [f"## VB dev (770 pairs): SI-SDR (E0 = {si_sdr(vbdev_e0):.3f} dB)", "",
              "| Method | seed 433 | seed 434 | seed 435 |", "| --- | ---: | ---: | ---: |"]
    for key, root in (("e1", "e2b-20261210/vbdev"), ("a1", CU / "vbdev"), ("e2b", "e2b-20261210/vbdev"), ("a2", CU / "vbdev")):
        cells = [load(Path(root) / f"{key}-seed{s}", 770) for s in SEEDS]
        lines.append(f"| {label[key]} | " + " | ".join(f"{si_sdr(c):.3f}" if c else "—" for c in cells) + " |")
    lines.append("")

    cats = sorted({r["diag_group"] for r in e0.values()} - {"healthy"})
    lines += ["## Pathological Breakdown by Diagnosis Group (PVQD test SI-SDR, dB, 3-seed mean)", "",
              "| Category | Count | E0 | " + " | ".join(n for _, n in GROUPS) + " |",
              "| --- | ---: | ---: | " + " | ".join("---:" for _ in GROUPS) + " |"]
    for cat in cats:
        names = [n for n, r in e0.items() if r["diag_group"] == cat]
        row = [cat, str(len(names)), f"{mean(float(e0[n]['enhanced_si_sdr']) for n in names):.2f}"]
        row += [f"{mean(seed_avg(k, 'si_sdr')[n] for n in names):.2f}" for k, _ in GROUPS]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    snr = {n: float(re.search(r"_snr=(-?\d+\.\d)", n).group(1)) for n in e0}
    lines += ["## PVQD test by SNR Bin (SI-SDR, dB, 3-seed mean)", "",
              "| Subset | SNR Bin | Count | E0 | " + " | ".join(n for _, n in GROUPS) + " | A1 − E1 | A2 − E2b |",
              "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in GROUPS) + " | ---: | ---: |"]
    avg = {k: seed_avg(k, "si_sdr") for k, _ in GROUPS}
    for sub in ("pathological", "healthy"):
        for lo, hi in SNR_BINS:
            names = [n for n, r in e0.items() if lo <= snr[n] < hi and (r["diag_group"] == "healthy") == (sub == "healthy")]
            m = {k: mean(avg[k][n] for n in names) for k, _ in GROUPS}
            lines.append(f"| {sub} | [{lo}, {min(hi, 14):g}{']' if hi > 14 else ')'} | {len(names)} | "
                         f"{mean(float(e0[n]['enhanced_si_sdr']) for n in names):.2f} | "
                         + " | ".join(f"{m[k]:.2f}" for k, _ in GROUPS)
                         + f" | {m['a1'] - m['e1']:+.2f} | {m['a2'] - m['e2b']:+.2f} |")
    lines.append("")

    long_dir = Path("test-20261210/a1long-seed433")
    if list(long_dir.glob("**/scores.csv")):
        lt = read_scores(long_dir)
        e1 = runs["e1", 433]
        lines += ["## Exploratory: A1-long (seed 433, 5 full epochs ~ 6,150 steps)", "",
                  "| Method | Healthy SI-SDR | Pathological SI-SDR | VB test Δ E0 | Held-out Δ E0 |", "| --- | ---: | ---: | ---: | ---: |"]
        for name, rows, k in (("E1 FT seed 433", e1, "e1"), ("A1-long seed 433", lt, "a1long")):
            vb = load(VB / "e1" if k == "e1" else VB / "replication-20261210" / f"{k}-seed433", 824)
            ho = load(HO / f"{k}-seed433", 796)
            lines.append(f"| {name} | {subset_mean(rows, 'healthy', 'si_sdr'):.3f} | {subset_mean(rows, 'pathological', 'si_sdr'):.3f} "
                         f"| {si_sdr(vb) - si_sdr(load(VB / 'e0')):+.3f} | {si_sdr(ho) - si_sdr(load(HO / 'e0', 796)):+.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
