"""Balanced 16-speaker PVQD-CHiME test subset (4 healthy M, 4 healthy F, 4 pathological M, 4 pathological F).

Step 1: pick speakers from the existing test split (deterministic, seed 433) and write balanced16_speakers.csv.
Step 2: recompute all methods on that subset from the existing per-utterance scores.csv files
        (no retraining, no re-inference), with speaker-level paired bootstrap CIs (1000 draws).

Selection rule: inside each (healthy/pathological x gender) cell keep only speakers with all 6 test clips,
sort by speaker id, then draw 4 without replacement with numpy default_rng(433). Healthy-M has exactly 4.

Usage (from P2/):  python3 scripts/analysis/balanced16.py
"""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/splits/pvqd_chime/pvqd_chime_test.csv"
TEST = ROOT / "results/kuma/test-20261210"
E0 = next((ROOT / "results/kuma/p0-20261209.kSc3D5/e0-test").glob("*/scores.csv"))
OUT = ROOT / "results/analysis/balanced16"
SEED, PER_CELL, DRAWS = 433, 4, 1000
SEEDS = (433, 434, 435)
METRICS = ("si_sdr", "estoi", "pesqc2", "fwssnr")
GROUPS = [  # key, label, exploratory?
    ("e1", "E1 FT", False), ("e2", "E2 KD α=0.25", False), ("kd010", "KD α=0.10", False),
    ("kd050", "KD α=0.50", False), ("e1b", "E1b L2-SP", False), ("e2b", "E2b healthy KD β=1", False),
    ("kd010e2b", "α=0.10+β=1", True), ("c1", "C1 FT+curriculum", True), ("c2", "C2 E2b+curriculum", True),
    ("a1", "A1 FT+noise aug", True), ("a2", "A2 E2b+noise aug", True)]
COMPARE = [("e1", "e0"), ("e2b", "e0"), ("e2", "e1"), ("kd010", "e1"), ("kd050", "e1"), ("e1b", "e1"),
           ("e2b", "e1"), ("kd010e2b", "e1"), ("c1", "e1"), ("c2", "e2b"), ("a1", "e1"), ("a2", "e2b")]


def pick_speakers():
    t = pd.read_csv(SPLIT)
    spk = t.groupby(["speaker_id", "diag_group", "gender"]).size().reset_index(name="n_clips")
    spk["status"] = np.where(spk.diag_group.eq("healthy"), "healthy", "pathological")
    rng = np.random.default_rng(SEED)
    rows = []
    for status in ("healthy", "pathological"):
        for gender in ("M", "F"):
            pool = spk[(spk.status == status) & (spk.gender == gender) & (spk.n_clips == 6)]
            pool = pool.sort_values("speaker_id").reset_index(drop=True)
            chosen = sorted(rng.choice(len(pool), size=PER_CELL, replace=False))
            for i in chosen:
                r = pool.loc[i]
                rows.append(dict(speaker_id=r.speaker_id, status=status, gender=gender,
                                 diag_group=r.diag_group, n_clips=int(r.n_clips)))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "balanced16_speakers.csv", index=False)
    files = t[t.speaker_id.isin([r["speaker_id"] for r in rows])]
    files.to_csv(OUT / "balanced16_files.csv", index=False)
    return {r["speaker_id"]: r["status"] for r in rows}


def read(path):
    with open(path) as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def run_dir(key, seed):
    return next((TEST / f"{key}-seed{seed}").glob("epoch-*/scores.csv"))


def boot(diff, spk_of, status_of, subset, rng):
    by = defaultdict(list)
    for n, v in diff.items():
        if subset == "all" or status_of[spk_of[n]] == subset:
            by[spk_of[n]].append(v)
    s = np.array([sum(v) for v in by.values()]); c = np.array([len(v) for v in by.values()])
    p = rng.integers(0, len(s), size=(DRAWS, len(s)))
    st = s[p].sum(1) / c[p].sum(1)
    return s.sum() / c.sum(), np.percentile(st, 2.5), np.percentile(st, 97.5)


def gap_boot(score, spk_of, status_of, rng):
    """healthy minus pathological mean, speakers resampled within each group."""
    out = {}
    for g in ("healthy", "pathological"):
        by = defaultdict(list)
        for n, v in score.items():
            if status_of[spk_of[n]] == g:
                by[spk_of[n]].append(v)
        s = np.array([sum(v) for v in by.values()]); c = np.array([len(v) for v in by.values()])
        p = rng.integers(0, len(s), size=(DRAWS, len(s)))
        out[g] = (s.sum() / c.sum(), s[p].sum(1) / c[p].sum(1))
    st = out["healthy"][1] - out["pathological"][1]
    return out["healthy"][0] - out["pathological"][0], np.percentile(st, 2.5), np.percentile(st, 97.5)


def main():
    status_of = pick_speakers()
    rng = np.random.default_rng(SEED)
    e0 = {n: r for n, r in read(E0).items() if r["speaker_id"] in status_of}
    spk_of = {n: r["speaker_id"] for n, r in e0.items()}
    assert len(e0) == 96, len(e0)
    avg = {"e0": {m: {n: float(e0[n][f"enhanced_{m}"]) for n in e0} for m in METRICS},
           "noisy": {m: {n: float(e0[n][f"noisy_{m}"]) for n in e0} for m in METRICS}}
    for key, _, _ in GROUPS:
        runs = [read(run_dir(key, s)) for s in SEEDS]
        avg[key] = {m: {n: np.mean([float(r[n][f"enhanced_{m}"]) for r in runs]) for n in e0} for m in METRICS}
    labels = {"noisy": "Noisy", "e0": "E0 Teacher", **{k: l + (" (exploratory)" if x else "") for k, l, x in GROUPS}}

    def mean(key, m, sub):
        v = [x for n, x in avg[key][m].items() if sub == "all" or status_of[spk_of[n]] == sub]
        return float(np.mean(v))

    rows = []
    for key in ["noisy", "e0"] + [k for k, _, _ in GROUPS]:
        row = {"method": labels[key]}
        for sub in ("all", "healthy", "pathological"):
            for m in METRICS:
                row[f"{sub}_{m}"] = round(mean(key, m, sub), 4)
        g, lo, hi = gap_boot(avg[key]["si_sdr"], spk_of, status_of, rng)
        row.update(gap_si_sdr=round(g, 3), gap_lo=round(lo, 3), gap_hi=round(hi, 3))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "balanced16_means.csv", index=False)

    comp = []
    for a, b in COMPARE:
        for sub in ("pathological", "healthy"):
            for m in ("si_sdr", "estoi"):
                d = {n: avg[a][m][n] - avg[b][m][n] for n in e0}
                p, lo, hi = boot(d, spk_of, status_of, sub, rng)
                comp.append(dict(comparison=f"{labels[a]} − {labels[b]}", subset=sub, metric=m,
                                 delta=round(p, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
    pd.DataFrame(comp).to_csv(OUT / "balanced16_paired.csv", index=False)

    spk = pd.read_csv(OUT / "balanced16_speakers.csv")
    L = ["# Balanced 16-speaker PVQD–CHiME test subset", "",
         "4 healthy M + 4 healthy F + 4 pathological M + 4 pathological F, 6 clips each (96 clips). "
         "Picked from the existing test split (healthy M has only 4 speakers, so 4 per cell). "
         "Rule: speakers with all 6 clips, sorted by id, numpy default_rng(433) draws 4 per cell. "
         "No retraining: same checkpoints and per-utterance scores as test-20261210, re-aggregated. "
         "3-seed mean per clip; CIs: speaker-level paired bootstrap, 1000 draws.", "",
         "Speakers: " + ", ".join(f"{r.speaker_id} ({r.status[0].upper()}{r.gender}, {r.diag_group})" for r in spk.itertuples()), "",
         "## SI-SDR (dB) and healthy–pathological gap", "",
         "| Method | All | Healthy | Pathological | Gap H−P [95% CI] | eSTOI path | PESQC2 path |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        L.append(f"| {r['method']} | {r['all_si_sdr']:.2f} | {r['healthy_si_sdr']:.2f} | {r['pathological_si_sdr']:.2f} | "
                 f"{r['gap_si_sdr']:.2f} [{r['gap_lo']:.2f}, {r['gap_hi']:.2f}] | {r['pathological_estoi']:.3f} | {r['pathological_pesqc2']:.2f} |")
    L += ["", "## Paired differences, SI-SDR (dB) [95% CI]", "", "| Comparison | Pathological | Healthy |", "| --- | ---: | ---: |"]
    c = pd.DataFrame(comp)
    for name in dict.fromkeys(c.comparison):
        cell = lambda s: (lambda x: f"{x.delta:+.3f} [{x.ci_lo:+.3f}, {x.ci_hi:+.3f}]")(c[(c.comparison == name) & (c.subset == s) & (c.metric == "si_sdr")].iloc[0])
        L.append(f"| {name} | {cell('pathological')} | {cell('healthy')} |")
    (OUT / "balanced16_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
