"""Curriculum extension summary (C1 = curriculum FT, C2 = curriculum + healthy KD β=1) next to E1 and E2b.

Run from results/kuma: python3 ../../scripts/report_curriculum.py > curriculum-20261211/curriculum_summary.md
"""

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from report_test import METRICS, SEEDS, SUBSETS, bootstrap, read_scores, subset_mean  # noqa: E402
from report_voicebank import load  # noqa: E402

GROUPS = [("e1", "E1 FT"), ("c1", "C1 Curriculum FT"), ("e2b", "E2b β=1"), ("c2", "C2 Curriculum + β=1")]
CU = Path("curriculum-20261211")
VB = Path("vb-diagnostic-20261209.6YZFlt")
HO = Path("heldout-20261210/results")


def si_sdr(record):
    return record["groups"]["all"]["enhanced"]["si_sdr"]


def main():
    rng = np.random.default_rng(433)
    label = dict(GROUPS, e0="E0 Teacher")
    e0 = read_scores(Path("p0-20261209.kSc3D5/e0-test"))
    runs = {(k, s): read_scores(Path("test-20261210") / f"{k}-seed{s}") for k, _ in GROUPS for s in SEEDS}

    diff_md = CU / "difficulty_stats.md"
    diff_txt = diff_md.read_text().strip() if diff_md.is_file() else "_See `difficulty_train.csv` for difficulty statistics._"
    lines = ["# Curriculum Training Extension (Post-lock Exploratory)", "",
             "Difficulty = E0 Teacher enhanced SI-SDR per PVQD train utterance (higher = easier). Epoch e samples only from the easiest "
             "p = 0.4 / 0.6 / 0.8 / 1.0 / 1.0 of the training pool; each epoch covers the pool once and fills remaining steps with replacement, "
             "matching E1/E2b step count, learning rate, and EMA. C2 applies no curriculum to the healthy KD batch. Selection uses PVQD val only.", "",
             "## Difficulty Distribution (E0 Teacher SI-SDR, dB)", "", diff_txt, "",
             "## Actual Curriculum Pool (curriculum.jsonl, seed 433)", "",
             "| Method | Epoch | Pool Size | Unique | Pool Min Score | Pool Mean Score | Drawn Min Score |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("c1", "c2"):
        for line in (CU / f"{key}-seed433" / "curriculum.jsonl").read_text().splitlines():
            r = json.loads(line)
            lines.append(f"| {label[key]} | {r['epoch'] + 1} | {r['pool']} | {r['unique']} | {r['pool_min_teacher_si_sdr']:.2f} "
                         f"| {r['pool_mean_teacher_si_sdr']:.2f} | {r['drawn_min_teacher_si_sdr']:.2f} |")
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
    for key, ref in (("c1", "e1"), ("c2", "e2b"), ("c2", "e1")):
        for sub in ("pathological", "healthy"):
            cells = []
            for metric, digits in (("si_sdr", 3), ("estoi", 4)):
                a, b = seed_avg(key, metric), seed_avg(ref, metric)
                point, low, high, _ = bootstrap({n: a[n] - b[n] for n in e0}, e0, sub, rng)
                cells.append(f"{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {label[key]} − {label[ref]} | {sub} | " + " | ".join(cells) + " |")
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
    for key, root in (("e1", "e2b-20261210/vbdev"), ("c1", CU / "vbdev"), ("e2b", "e2b-20261210/vbdev"), ("c2", CU / "vbdev")):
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
    print("\n".join(lines))


if __name__ == "__main__":
    main()
