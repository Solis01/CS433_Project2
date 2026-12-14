#!/usr/bin/env python
"""Speaker-independent train/val/test split for the PVQD-CHiME pairs.

One fixed split for the whole team (seed 433). No speaker appears in two sets.
Stratified by coarse diagnosis group and gender; every diagnosis group is in test.

Usage (Python >= 3.8, needs pandas + openpyxl):
    python make_pvqd_split.py --demographics Demographics.xlsx \
        --audio_dir /path/to/pvqd_enh_chime/audio/tt/clean --out_dir splits
    # or, without the audio locally:
    python make_pvqd_split.py --demographics Demographics.xlsx \
        --file_list clean_file_list.txt --out_dir splits

clean/ and noisy/ use the same file names, so the CSVs index both.
"""
import argparse
import os
import random
import re

import pandas as pd

SEED = 433
FRACS = {"val": 0.15, "test": 0.15}  # the rest is train (~70%)

# Coarse diagnosis groups. A mixed label goes to the group of its FIRST
# condition, e.g. "Atrophy, MTD" -> atrophy, "MTD, atrophy" -> MTD.
GROUP_RULES = [
    ("MTD", r"\bmtd\b|pvfm"),
    ("paralysis_paresis", r"paral|parlys|pares|hypomobility"),
    ("atrophy", r"atroph"),
    ("neurological", r"parkinson|tremor|spasmodic"),
    ("lesion_structural", r"lesion|polyp|paolyp|cyst|nodule|edema|scar|granulom|leukoplakia|phonotrauma"),
    ("other_disorder", r"laryngitis|stenosis|cancer|carcinoma|goiter|cough"),
]


def diagnosis_group(pid, diag):
    if pid.upper().startswith("BL"):
        return "healthy"
    d = "" if pd.isna(diag) else str(diag).strip()
    if d == "" or d.lower() == "nan":
        return "unknown"
    if d.upper() == "N":
        return "healthy"
    if d.upper() == "Y":
        return "disorder_unspecified"
    low = d.lower()
    hits = []
    for name, pat in GROUP_RULES:
        m = re.search(pat, low)
        if m:
            hits.append((m.start(), name))
    if not hits:
        raise ValueError("Unmapped diagnosis %r for %s" % (d, pid))
    return min(hits)[1]


def norm_gender(g):
    g = str(g).strip().lower()
    if g in ("f", "female"):
        return "F"
    if g in ("m", "male"):
        return "M"
    return "U"


def load_demographics(path):
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Participant ID"].notna()].copy()
    df["speaker_key"] = df["Participant ID"].astype(str).str.strip().str.upper()
    df["gender"] = df["Gender"].map(norm_gender)
    df["diagnosis"] = df["Diagnosis"].apply(lambda x: "" if pd.isna(x) else str(x).strip())
    df["diag_group"] = [diagnosis_group(p, d) for p, d in zip(df["speaker_key"], df["Diagnosis"])]
    return df.set_index("speaker_key")


def list_files(audio_dir, file_list):
    if file_list:
        with open(file_list) as f:
            names = [l.strip() for l in f if l.strip()]
    else:
        names = [n for n in os.listdir(audio_dir) if n.lower().endswith(".wav")]
    return sorted(set(names))


def spaced_pick(n, k):
    """k indices spread evenly over range(n), so a gender-sorted list stays balanced."""
    return sorted({int((j + 0.5) * n / k) for j in range(k)}) if k > 0 else []


def assign_speakers(spk_df, seed):
    rng = random.Random(seed)
    split = {}
    for grp in sorted(spk_df["diag_group"].unique()):
        sub = spk_df[spk_df["diag_group"] == grp]
        order = []
        for g in sorted(sub["gender"].unique()):  # F block, then M block, each shuffled
            ids = sorted(sub.index[sub["gender"] == g])
            rng.shuffle(ids)
            order += ids
        n = len(order)
        n_test = max(1, int(round(FRACS["test"] * n)))
        n_val = int(round(FRACS["val"] * n)) if n >= 3 else 0
        if n >= 4:
            n_val = max(1, n_val)
        test_idx = set(spaced_pick(n, n_test))
        rest = [s for i, s in enumerate(order) if i not in test_idx]
        val_idx = set(spaced_pick(len(rest), n_val))
        for i in test_idx:
            split[order[i]] = "test"
        for i, s in enumerate(rest):
            split[s] = "val" if i in val_idx else "train"
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demographics", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio_dir")
    src.add_argument("--file_list")
    ap.add_argument("--out_dir", default="splits")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    demo = load_demographics(args.demographics)
    files = list_files(args.audio_dir, args.file_list)
    rows = []
    for fn in files:
        spk = fn.split("_")[0]
        key = spk.upper()
        if key not in demo.index:
            raise KeyError("Speaker %s (file %s) not in demographics" % (spk, fn))
        rows.append((fn, spk, key))
    fdf = pd.DataFrame(rows, columns=["filename", "speaker_id", "speaker_key"])

    spk_df = demo.loc[sorted(fdf["speaker_key"].unique()), ["gender", "diagnosis", "diag_group", "Age"]]
    split = assign_speakers(spk_df, args.seed)
    spk_df = spk_df.assign(split=[split[k] for k in spk_df.index])

    fdf = fdf.join(spk_df, on="speaker_key")
    os.makedirs(args.out_dir, exist_ok=True)
    cols = ["filename", "speaker_id", "diagnosis", "diag_group", "gender"]
    for s in ("train", "val", "test"):
        fdf[fdf["split"] == s][cols].sort_values("filename").to_csv(
            os.path.join(args.out_dir, "pvqd_chime_%s.csv" % s), index=False)
    spk_out = spk_df.reset_index().rename(columns={"speaker_key": "speaker_key_upper", "Age": "age"})
    spk_out.to_csv(os.path.join(args.out_dir, "pvqd_speakers_split.csv"), index=False)

    # sanity checks
    per_spk = fdf.groupby("speaker_key")["split"].nunique()
    assert (per_spk == 1).all(), "speaker leakage!"
    assert set(spk_df[spk_df.split == "test"].diag_group) == set(spk_df.diag_group)

    lines = ["seed=%d" % args.seed, "",
             "Speakers / files per split:"]
    for s in ("train", "val", "test"):
        lines.append("  %-5s %4d speakers  %5d files" % (
            s, (spk_df.split == s).sum(), (fdf.split == s).sum()))
    lines += ["", "Speakers by diag_group x split:",
              pd.crosstab(spk_df.diag_group, spk_df.split, margins=True)[["train", "val", "test", "All"]].to_string(),
              "", "Speakers by gender x split:",
              pd.crosstab(spk_df.gender, spk_df.split, margins=True)[["train", "val", "test", "All"]].to_string(),
              "", "Files by diag_group x split:",
              pd.crosstab(fdf.diag_group, fdf.split, margins=True)[["train", "val", "test", "All"]].to_string()]
    summary = "\n".join(lines)
    with open(os.path.join(args.out_dir, "split_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
