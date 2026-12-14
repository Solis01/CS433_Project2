"""Stats + integrity check for augment.csv. usage: augment_stats.py OUT_DIR"""
import csv
import os
import sys
from collections import Counter

import numpy as np
import soundfile as sf

out = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(out, "augment.csv"))))
tr = os.path.join(out, "tr")
noisy, clean = sorted(os.listdir(f"{tr}/noisy")), sorted(os.listdir(f"{tr}/clean"))
assert len(rows) == 4920 and noisy == clean == sorted(r["filename"] for r in rows)
for r in rows:  # clean link points at the original clean file; lengths match
    assert os.path.basename(os.path.realpath(f"{tr}/clean/{r['filename']}")) == r["clean_file"]
    if r["aug_index"] != "0":
        assert sf.info(f"{tr}/noisy/{r['filename']}").frames == sf.info(f"{tr}/clean/{r['filename']}").frames
assert all(c == 4 for c in Counter(r["clean_file"] for r in rows).values())

# realised SNR of new mixes (after PCM_16 write)
real = []
for r in rows:
    if r["aug_index"] != "0":
        x, _ = sf.read(f"{tr}/clean/{r['filename']}")
        y, _ = sf.read(f"{tr}/noisy/{r['filename']}")
        real.append(10 * np.log10(np.sum(x ** 2) / np.sum((y - x) ** 2)) - float(r["snr"]))
real = np.abs(real)

groups = {"Original (aug0)": ["0"], "Augmented (aug1-3)": ["1", "2", "3"], "Total": ["0", "1", "2", "3"]}
bins = [(-6, -1), (-1, 4), (4, 9), (9, 14.01)]
print("| Subset | N | CAF | PED | STR | BUS | SNR Mean +- std | [-6,-1) | [-1,4) | [4,9) | [9,14] |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, idx in groups.items():
    sub = [r for r in rows if r["aug_index"] in idx]
    c = Counter(r["noise_type"] for r in sub)
    s = np.array([float(r["snr"]) for r in sub])
    pct = lambda v: f"{100 * v / len(sub):.1f}%"
    b = [pct(((s >= lo) & (s < hi)).sum()) for lo, hi in bins]
    print(f"| {name} | {len(sub)} | " + " | ".join(pct(c[t]) for t in ["CAF", "PED", "STR", "BUS"])
          + f" | {s.mean():.2f} ± {s.std():.2f} | " + " | ".join(b) + " |")
for k in "123":
    s = np.array([float(r["snr"]) for r in rows if r["aug_index"] == k])
    print(f"aug{k}: SNR min {s.min():.1f} max {s.max():.1f} mean {s.mean():.2f}")
h = Counter((r["aug_index"] != "0", r["diag_group"] == "healthy") for r in rows)
print(f"new pairs: {h[(True, True)]} healthy / {h[(True, False)]} pathological")
clip = Counter(r["aug_index"] != "0" for r in rows
               if np.max(np.abs(sf.read(f"{tr}/noisy/{r['filename']}")[0])) >= 32767 / 32768)
print(f"clipped (PCM_16 full scale): original {clip[False]}/1230, new {clip[True]}/3690")
print(f"realised-vs-nominal SNR |diff| dB: median {np.median(real):.3f}, p99 {np.percentile(real, 99):.3f}, max {real.max():.3f}")
print("integrity OK: 4920 pairs, clean/noisy names identical, 4 per clean file, lengths match")
