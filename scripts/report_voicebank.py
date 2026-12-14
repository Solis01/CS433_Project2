"""Summarize VoiceBank–DEMAND test results of the locked PVQD checkpoints (all groups, all seeds)."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

GROUPS = [("e1", "E1 FT"), ("e2", "E2 KD α=0.25"), ("e1b", "E1b L2-SP"), ("kd010", "KD α=0.10"),
          ("kd050", "KD α=0.50"), ("e2b", "E2b β=1"), ("e2b10", "E2b β=10"), ("e2b50", "E2b β=50"),
          ("kd010e2b", "α=0.10+β=1 (exploratory)")]
METRICS = ("pesqc2", "estoi", "si_sdr", "fwssnr")


def load(directory, utterances=824):
    paths = list(directory.glob("*/summary.json"))
    if len(paths) != 1:
        return None
    record = json.loads(paths[0].read_text())
    assert record["groups"]["all"]["utterances"] == utterances, paths[0]
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="vb-diagnostic batch directory")
    parser.add_argument("--heldout", type=int, metavar="N",
                        help="held-out LibriSpeech+WHAM! batch: flat results/<key>-seed<s> layout, N utterances")
    args = parser.parse_args()
    root = args.root
    n = args.heldout or 824
    e0 = load(root / "results" / "e0" if args.heldout else root / "e0", n)
    found = {}
    for key, _ in GROUPS:
        for seed in (433, 434, 435):
            # seed 433 of E1/E2 came from the first diagnostic run, the rest from replication-20261210
            if args.heldout:
                directory = root / "results" / f"{key}-seed{seed}"
            else:
                directory = root / key if seed == 433 and key in ("e1", "e2") else root / "replication-20261210" / f"{key}-seed{seed}"
            record = load(directory, n)
            if record:
                found[key, seed] = record

    def score(record, name="si_sdr"):
        return record["groups"]["all"]["enhanced"][name]

    title, note = ("# Held-out Healthy Set: LibriSpeech test-clean + WHAM! tt",
                   f"{n} pairs, 40 speakers, SNR U[-6, 14] dB; unseen speakers and noise conditions. Evaluated with PVQD validation-selected checkpoints.") \
        if args.heldout else ("# VoiceBank-DEMAND Out-of-Domain Evaluation (All Methods)",
                              "Official test set of 824 pairs (p232, p257), 16 kHz. Evaluated with PVQD validation-selected checkpoints.")
    lines = [
        title,
        "",
        note,
        "",
        "| Method | Seed | Weights | PESQC2 | eSTOI | SI-SDR (dB) | fwSSNR (dB) | SI-SDR Δ E0 (dB) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(label, seed, record):
        values = " | ".join(f"{score(record, m):.3f}" for m in METRICS)
        return f"| {label} | {seed} | {record['weights'].upper()} | {values} | {score(record) - score(e0):+.3f} |"
    lines.append(row("E0 Teacher", "—", e0))
    for key, label in GROUPS:
        for seed in (433, 434, 435):
            if (key, seed) in found:
                lines.append(row(label, seed, found[key, seed]))

    lines.extend(["", "## Multi-Seed Summary (SI-SDR)", ""])
    for key, label in GROUPS:
        values = [score(found[key, s]) - score(e0) for s in (433, 434, 435) if (key, s) in found]
        if len(values) >= 2:
            lines.append(f"- {label}: Δ E0 = {mean(values):+.3f} +- {stdev(values):.3f} dB ({len(values)} seeds).")
    for ref in ("e1", "e2"):
        ref_label = dict(GROUPS)[ref]
        for key, label in GROUPS:
            if key == ref or (ref == "e2" and key == "e1"):
                continue
            paired = [score(found[key, s]) - score(found[ref, s]) for s in (433, 434, 435)
                      if (key, s) in found and (ref, s) in found]
            if len(paired) >= 2:
                lines.append(f"- Paired {label} - {ref_label}: {mean(paired):+.3f} +- {stdev(paired):.3f} dB ({len(paired)} seeds).")
    lines.extend(["", "Error bars denote sample standard deviation across seeds."])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
