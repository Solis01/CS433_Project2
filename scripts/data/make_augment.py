"""Noise augmentation for PVQD-CHiME train (fallback: original CHiME3 backgrounds unavailable).

Noise pool = residuals noisy - clean of the 1,230 original train pairs (train only, no val/test).
Mixing follows StoRM preprocessing/create_data.py + utils.obtain_noise_file (chime):
uniform type from CAF/PED/STR/BUS, random segment of that type, random crop of speech length,
SNR ~ U[-6, 14], noise scaled to speech power, no post normalisation, PCM_16 write.
Deviations: the segment comes from the residual pool (excluding the utterance's own residual);
if no segment of the chosen type is long enough, random same-type segments are concatenated.

usage: make_augment.py SPLIT_CSV TR_DIR OUT_DIR
"""
import csv
import os
import re
import sys

import numpy as np
import soundfile as sf

TYPES = ["CAF", "PED", "STR", "BUS"]
SEEDS = [4331, 4332, 4333]
NAME = re.compile(r"^(.*)_noise=([A-Z]+)_snr=(-?\d+\.\d)\.wav$")
CLIP = 32767 / 32768


def main(split_csv, tr_dir, out_dir):
    rows = list(csv.DictReader(open(split_csv)))
    assert len(rows) == 1230, len(rows)
    rows.sort(key=lambda r: r["filename"])
    clean, pool = {}, {t: [] for t in TYPES}
    clipped = 0
    for r in rows:
        f = r["filename"]
        x, sr = sf.read(os.path.join(tr_dir, "clean", f))
        y, sr2 = sf.read(os.path.join(tr_dir, "noisy", f))
        assert sr == sr2 == 16000 and x.shape == y.shape, f
        clean[f] = x
        if np.max(np.abs(y)) >= CLIP:  # clipped mix -> residual is not the true noise
            clipped += 1
            continue
        pool[NAME.match(f).group(2)].append((f, y - x))
    for t in TYPES:
        assert pool[t], t

    os.makedirs(os.path.join(out_dir, "tr", "clean"))
    os.makedirs(os.path.join(out_dir, "tr", "noisy"))
    for split in ("cv", "tt"):
        os.symlink(os.path.join(os.path.dirname(tr_dir.rstrip("/")), split), os.path.join(out_dir, split))

    manifest, concat = [], 0
    for r in rows:
        f = r["filename"]
        os.symlink(os.path.realpath(os.path.join(tr_dir, "noisy", f)), os.path.join(out_dir, "tr", "noisy", f))
        os.symlink(os.path.realpath(os.path.join(tr_dir, "clean", f)), os.path.join(out_dir, "tr", "clean", f))
        base, t, snr = NAME.match(f).groups()
        manifest.append([f, f, r["speaker_id"], r["diag_group"], t, snr, 0])
    for k, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        for r in rows:
            f = r["filename"]
            x = clean[f]
            n = len(x)
            t = TYPES[rng.integers(len(TYPES))]
            cands = [s for g, s in pool[t] if g != f]
            long_enough = [s for s in cands if len(s) >= n]
            if long_enough:
                seg = long_enough[rng.integers(len(long_enough))]
            else:
                concat += 1
                parts, total = [], 0
                while total < n + 1:
                    s = cands[rng.integers(len(cands))]
                    parts.append(s)
                    total += len(s)
                seg = np.concatenate(parts)
            start = rng.integers(len(seg) - n + 1)
            noise = seg[start:start + n]
            snr = rng.uniform(-6, 14)
            noise_power = np.mean(noise ** 2)
            speech_power = np.mean(x ** 2)
            y = x + np.sqrt(speech_power * 10 ** (-snr / 10) / noise_power) * noise
            base = NAME.match(f).group(1)
            out = f"{base}_noise={t}_snr={snr:.1f}_aug{k}.wav"
            sf.write(os.path.join(out_dir, "tr", "noisy", out), y, 16000, subtype="PCM_16")
            os.symlink(os.path.realpath(os.path.join(tr_dir, "clean", f)), os.path.join(out_dir, "tr", "clean", out))
            manifest.append([out, f, r["speaker_id"], r["diag_group"], t, f"{snr:.1f}", k])

    with open(os.path.join(out_dir, "augment.csv"), "x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "clean_file", "speaker_id", "diag_group", "noise_type", "snr", "aug_index"])
        w.writerows(manifest)
    print(f"pairs={len(manifest)} clipped_excluded_from_pool={clipped} "
          f"pool={ {t: len(pool[t]) for t in TYPES} } concat_fallback={concat}")


if __name__ == "__main__":
    main(*sys.argv[1:])
