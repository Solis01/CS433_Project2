"""
General speech-enhancement metrics evaluator (compatible with both VBD and PVQD manifests).

Uses the exact same ESTOI, PESQ-WB, fwSSNR, and SI-SDR definitions as scripts/exp01_metrics.py,
but dynamically discovers all `noise_type` and `snr_db` buckets from the manifest and outputs:
  - noisy_metrics.csv & <out_prefix>_metrics.csv  (per-utterance)
  - summary.csv                                   (All)
  - metrics_by_noise.csv                          (per noise_type)
  - metrics_by_snr.csv                            (per discrete SNR or binned SNR)
  - metrics_by_noise_snr.csv                      (noise_type x SNR grid when discrete)

Usage:
    python scripts/eval_metrics_general.py \
        --manifest datasets/vbd_manifest.csv --split tt \
        --enhanced_dir outputs/exp04_vbd_b1/tt \
        --results_dir results/exp04_vbd_b1 \
        --system B1_vbd_zeroshot --out_prefix vbd_b1
"""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf
from pesq import pesq
from pystoi import stoi

SR = 16000
METRICS = ("estoi", "pesq_wb", "fwssnr", "si_sdr")
BANDS = [100, 200, 250, 315, 400, 500, 630, 800, 1000, 1250,
         1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000]


def read_wav(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.asarray(x, dtype=np.float64), int(sr)


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    out = [{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)


def si_sdr(ref, deg):
    alpha = np.dot(deg, ref) / (np.dot(ref, ref) + 1e-12)
    target = alpha * ref
    noise = deg - target
    return 10.0 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12))


def _band_bins(n_fft, sr, bands=BANDS):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bins = []
    for lo, hi in zip(bands[:-1], bands[1:]):
        sel = np.where((freqs >= lo) & (freqs < hi))[0]
        if sel.size:
            bins.append(sel)
    return bins


def fwssnr(ref, deg, sr=SR, n_fft=512, win_s=0.025, hop_s=0.010,
           snr_floor=-10.0, snr_ceil=35.0):
    nper = int(round(win_s * sr))
    hop = int(round(hop_s * sr))
    kw = dict(fs=sr, window="hamming", nperseg=nper, noverlap=nper - hop,
              nfft=n_fft, boundary=None, padded=False)
    _, _, Zr = scipy.signal.stft(ref, **kw)
    _, _, Zd = scipy.signal.stft(deg, **kw)
    Pr, Pe = np.abs(Zr) ** 2, np.abs(Zd - Zr) ** 2
    frame_e = Pr.sum(axis=0) + 1e-12
    num, den = 0.0, 0.0
    for bins in _band_bins(n_fft, sr):
        p = Pr[bins].sum(axis=0)
        e = Pe[bins].sum(axis=0) + 1e-12
        w = p / frame_e
        seg = np.clip(10.0 * np.log10(np.maximum(p, 1e-12) / e), snr_floor, snr_ceil)
        num += float(np.sum(w * seg))
        den += float(np.sum(w))
    return num / (den + 1e-12)


def pesq_wb(ref, deg):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(pesq(SR, ref, deg, "wb"))
    except Exception:
        return float("nan")


def estoi(ref, deg):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(stoi(ref, deg, SR, extended=True))
    except Exception:
        return float("nan")


def compute_pair(clean, test, meta):
    n = min(len(clean), len(test))
    c, t = clean[:n], test[:n]
    return dict(meta, length_s=f"{n / SR:.2f}",
                estoi=estoi(c, t), pesq_wb=pesq_wb(c, t),
                fwssnr=fwssnr(c, t), si_sdr=si_sdr(c, t))


def mean_metrics(rows):
    out = {"n": len(rows)}
    for m in METRICS:
        vals = np.array([r[m] for r in rows], dtype=np.float64)
        out[m] = float(np.nanmean(vals))
        out[f"{m}_std"] = float(np.nanstd(vals))
    return out


def snr_bucket(snr_val: float, discrete_snrs) -> str:
    if discrete_snrs is not None:
        return f"{snr_val:g}dB"
    if snr_val < 0.0:
        return "<0dB"
    if snr_val < 5.0:
        return "0-5dB"
    if snr_val < 10.0:
        return "5-10dB"
    return ">=10dB"


def print_table(title, rows, key_col):
    print(f"\n--- {title} ---")
    print(f"{'system':<22}{key_col:<14}{'n':>5}{'ESTOI':>9}{'PESQ-WB':>9}{'fwSSNR':>9}{'SI-SDR':>9}")
    for r in rows:
        print(f"{r['system']:<22}{str(r[key_col]):<14}{r['n']:>5}"
              f"{r['estoi']:>9.4f}{r['pesq_wb']:>9.4f}"
              f"{r['fwssnr']:>9.4f}{r['si_sdr']:>9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="tt")
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--noisy_dir", default=None)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out_prefix", default="enhanced")
    args = ap.parse_args()

    en_dir = Path(args.enhanced_dir)
    res = Path(args.results_dir)
    noisy_fb = Path(args.noisy_dir) if args.noisy_dir else None

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"No rows with split={args.split} in {args.manifest}")
    print(f"[data] {len(rows)} '{args.split}' utterances ({args.manifest})")

    noisy_rows, enh_rows = [], []
    for i, r in enumerate(rows, 1):
        clean_p = Path(r["clean_path"])
        noisy_p = Path(r["noisy_path"])
        if not noisy_p.is_file() and noisy_fb is not None:
            noisy_p = noisy_fb / r["filename"]
        enh_p = en_dir / r["filename"]
        if not enh_p.is_file():
            raise SystemExit(f"missing enhanced file: {enh_p}")

        clean, sc = read_wav(clean_p)
        noisy, sn = read_wav(noisy_p)
        enh, se = read_wav(enh_p)
        assert sc == sn == se == SR, f"{r['filename']}: sr {sc}/{sn}/{se} != {SR}"

        meta = dict(filename=r["filename"], speaker_id=r["speaker_id"],
                    noise_type=r["noise_type"], snr_db=float(r["snr_db"]))
        noisy_rows.append(compute_pair(clean, noisy, meta))
        enh_rows.append(compute_pair(clean, enh, meta))

        if i % 50 == 0 or i == len(rows):
            print(f"  [{i}/{len(rows)}] done")

    write_csv(res / "noisy_metrics.csv", noisy_rows)
    write_csv(res / f"{args.out_prefix}_metrics.csv", enh_rows)

    b0 = {"system": "B0_noisy", "group": "All", **mean_metrics(noisy_rows)}
    b1 = {"system": args.system, "group": "All", **mean_metrics(enh_rows)}
    delta = {"system": f"{args.system}_minus_B0", "group": "All", "n": b1["n"],
             **{m: b1[m] - b0[m] for m in METRICS}}
    write_csv(res / "summary.csv", [b0, b1, delta])
    print_table("Summary (All)", [b0, b1], "group")

    # Dynamic per-noise breakdown
    noises = sorted({r["noise_type"] for r in enh_rows})
    by_noise = []
    for sys_name, rws in (("B0_noisy", noisy_rows), (args.system, enh_rows)):
        for noise in noises:
            sub = [r for r in rws if r["noise_type"] == noise]
            if sub:
                by_noise.append({"system": sys_name, "noise_type": noise, **mean_metrics(sub)})
    write_csv(res / "metrics_by_noise.csv", by_noise)
    print_table("By Noise Type", [r for r in by_noise if r["system"] == args.system], "noise_type")

    # Dynamic per-SNR breakdown (exact if <= 8 unique SNRs like VBD, else binned like PVQD)
    unique_snrs = sorted({r["snr_db"] for r in enh_rows})
    discrete_snrs = unique_snrs if len(unique_snrs) <= 8 else None
    bucket_order = (
        [f"{s:g}dB" for s in unique_snrs]
        if discrete_snrs is not None
        else ["<0dB", "0-5dB", "5-10dB", ">=10dB"]
    )
    by_snr = []
    for sys_name, rws in (("B0_noisy", noisy_rows), (args.system, enh_rows)):
        for bkt in bucket_order:
            sub = [r for r in rws if snr_bucket(r["snr_db"], discrete_snrs) == bkt]
            if sub:
                by_snr.append({"system": sys_name, "snr_bucket": bkt, **mean_metrics(sub)})
    write_csv(res / "metrics_by_snr.csv", by_snr)
    print_table("By SNR", [r for r in by_snr if r["system"] == args.system], "snr_bucket")

    # Noise x SNR grid (crucial for VBD tt where 5 unseen noises x 4 SNRs)
    by_grid = []
    for noise in noises:
        for bkt in bucket_order:
            sub = [
                r for r in enh_rows
                if r["noise_type"] == noise and snr_bucket(r["snr_db"], discrete_snrs) == bkt
            ]
            if sub:
                by_grid.append({"system": args.system, "noise_type": noise, "snr_bucket": bkt, **mean_metrics(sub)})
    write_csv(res / "metrics_by_noise_snr.csv", by_grid)

    n_nan = sum(np.isnan(r[m]) for r in noisy_rows + enh_rows for m in METRICS)
    if n_nan:
        print(f"[warn] {n_nan} NaN metric values")
    print(f"\n[done] -> {res}/{{summary,metrics_by_noise,metrics_by_snr,metrics_by_noise_snr}}.csv")


if __name__ == "__main__":
    main()
