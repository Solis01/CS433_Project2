"""Turn E0 Teacher scores on PVQD train into the curriculum difficulty table and print its statistics.

Difficulty = Teacher enhanced SI-SDR per utterance (higher = easier). SNR comes from the filename (`..._snr=2.2.wav`).
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

SNR_BINS = ((-6, -1), (-1, 4), (4, 9), (9, 14.01))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_csv", type=Path, help="pvqd_chime_train.csv")
    parser.add_argument("teacher_scores", type=Path, help="E0 scores.csv on PVQD train")
    parser.add_argument("out_csv", type=Path)
    args = parser.parse_args()

    with args.split_csv.open(newline="", encoding="utf-8") as stream:
        split = list(csv.DictReader(stream))
    with args.teacher_scores.open(newline="", encoding="utf-8") as stream:
        teacher = {row["filename"]: float(row["enhanced_si_sdr"]) for row in csv.DictReader(stream)}
    if {row["filename"] for row in split} != set(teacher) or len(split) != 1230:
        raise ValueError("Teacher scores must cover exactly the 1,230 PVQD train files")

    rows = []
    for row in split:
        snr = float(re.search(r"_snr=(-?[\d.]+)\.wav$", row["filename"]).group(1))
        rows.append(dict(filename=row["filename"], speaker_id=row["speaker_id"], diag_group=row["diag_group"],
                         snr=snr, teacher_si_sdr=round(teacher[row["filename"]], 4)))
    with args.out_csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def group(row):
        return "healthy" if row["diag_group"] == "healthy" else "pathological"

    def snr_bin(row):
        return next(f"[{lo}, {min(hi, 14):g}) dB" for lo, hi in SNR_BINS if lo <= row["snr"] < hi)

    cells = defaultdict(list)
    for row in rows:
        for g in (group(row), "all"):
            for b in (snr_bin(row), "all"):
                cells[g, b].append(row["teacher_si_sdr"])
    bins = [f"[{lo}, {min(hi, 14):g}) dB" for lo, hi in SNR_BINS] + ["all"]
    print("| Subset | " + " | ".join(f"SNR {b}" if b != "all" else "All" for b in bins) + " |")
    print("| --- |" + " ---: |" * len(bins))
    for g in ("healthy", "pathological", "all"):
        print(f"| {g} | " + " | ".join(f"{mean(cells[g, b]):.2f} (n={len(cells[g, b])})" for b in bins) + " |")
    ranked = sorted(rows, key=lambda r: -r["teacher_si_sdr"])
    print("\n| Pool (easiest top p) | Count | Pathological Share | Mean SNR (dB) | Min teacher_si_sdr |\n| --- | ---: | ---: | ---: | ---: |")
    for p in (0.4, 0.6, 0.8, 1.0):
        pool = ranked[:math.ceil(p * len(ranked))]  # same pool size rule as train.py
        share = sum(group(r) == "pathological" for r in pool) / len(pool)
        print(f"| {p:.1f} | {len(pool)} | {share:.1%} | {mean(r['snr'] for r in pool):.2f} | {pool[-1]['teacher_si_sdr']:.2f} |")


if __name__ == "__main__":
    main()
