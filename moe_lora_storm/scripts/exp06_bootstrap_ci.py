"""
EXP 06 - Paired Bootstrap 95% CI & Wilcoxon Signed-Rank Statistical Test.

Compares two systems strictly paired by `filename` across `All` utterances and every
SNR bucket (e.g. PVQD `<0 dB` n=96, `0-5 dB`, `5-10 dB`, `>=10 dB`).

Usage:
    python scripts/exp06_bootstrap_ci.py \
        --sys_a results/exp04_vbd_moe_top2_e4_r2_lr3e-4_pvqd/moe_top2_pvqd_metrics.csv \
        --sys_b results/exp04_vbd_single_lora_r8_pvqd/pvqd_single_r8_metrics.csv \
        --label_a MoE_top2_routed --label_b Single_r8 \
        --out_json results/exp06_step3_routing_ablation/ci_top2_vs_single.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

METRICS = ("estoi", "pesq_wb", "fwssnr", "si_sdr")


def load_metrics_by_file(csv_path: str) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["filename"]] = {
                "filename": r["filename"],
                "speaker_id": r.get("speaker_id", ""),
                "noise_type": r.get("noise_type", ""),
                "snr_db": float(r["snr_db"]),
                "estoi": float(r["estoi"]),
                "pesq_wb": float(r["pesq_wb"]),
                "fwssnr": float(r["fwssnr"]),
                "si_sdr": float(r["si_sdr"]),
            }
    if not out:
        raise SystemExit(f"No rows in {csv_path}")
    return out


def snr_bucket(snr: float, discrete: bool) -> str:
    if discrete:
        return f"{snr:.1f} dB"
    if snr < 0.0:
        return "<0 dB"
    if snr < 5.0:
        return "0-5 dB"
    if snr < 10.0:
        return "5-10 dB"
    return ">=10 dB"


def paired_stats(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    mean_diff = float(diff.mean())
    win_rate = float((diff > 0.0).mean())

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    if np.allclose(diff, 0.0):
        p_wilcoxon = 1.0
        p_ttest = 1.0
    else:
        try:
            _, p_wilcoxon = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_wilcoxon = float(p_wilcoxon)
        except ValueError:
            p_wilcoxon = 1.0
        _, p_ttest = stats.ttest_rel(a, b)
        p_ttest = float(p_ttest) if np.isfinite(p_ttest) else 1.0

    return {
        "n": int(n),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "diff": round(mean_diff, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_wilcoxon": float(f"{p_wilcoxon:.4g}"),
        "p_ttest": float(f"{p_ttest:.4g}"),
        "win_rate": round(win_rate, 4),
    }


def compare_systems(
    path_a: str,
    path_b: str,
    label_a: str,
    label_b: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict:
    rows_a = load_metrics_by_file(path_a)
    rows_b = load_metrics_by_file(path_b)
    common = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    if len(common) != len(rows_a) or len(common) != len(rows_b):
        raise SystemExit(
            f"Filename mismatch: A={len(rows_a)}, B={len(rows_b)}, common={len(common)}"
        )

    unique_snrs = sorted(set(round(rows_a[fn]["snr_db"], 2) for fn in common))
    discrete = len(unique_snrs) <= 8

    groups: Dict[str, List[str]] = defaultdict(list)
    groups["All"] = common
    for fn in common:
        groups[snr_bucket(rows_a[fn]["snr_db"], discrete)].append(fn)

    if discrete:
        group_order = ["All"] + sorted(
            [k for k in groups if k != "All"], key=lambda s: float(s.split()[0])
        )
    else:
        group_order = ["All"] + [
            k for k in ("<0 dB", "0-5 dB", "5-10 dB", ">=10 dB") if k in groups
        ]

    report = {
        "label_a": label_a,
        "label_b": label_b,
        "path_a": str(path_a),
        "path_b": str(path_b),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "groups": {},
    }

    for g_name in group_order:
        fns = groups[g_name]
        report["groups"][g_name] = {}
        for m in METRICS:
            arr_a = np.array([rows_a[fn][m] for fn in fns], dtype=np.float64)
            arr_b = np.array([rows_b[fn][m] for fn in fns], dtype=np.float64)
            report["groups"][g_name][m] = paired_stats(arr_a, arr_b, n_boot=n_boot, seed=seed)

    return report


def print_report(rep: Dict):
    print(f"\n================ Paired Bootstrap 95% CI: {rep['label_a']} minus {rep['label_b']} ================")
    header = (
        f"{'Group':>8s} {'N':>4s} | "
        f"{'dSI-SDR [95% CI] (p_W)':>32s} | "
        f"{'dPESQ [95% CI]':>24s} | "
        f"{'dESTOI [95% CI]':>24s} | "
        f"{'dfwSSNR [95% CI]':>24s}"
    )
    print(header)
    print("-" * len(header))
    for g_name, md in rep["groups"].items():
        s = md["si_sdr"]
        p = md["pesq_wb"]
        e = md["estoi"]
        f = md["fwssnr"]
        star = "*" if s["ci_excludes_zero"] else " "
        print(
            f"{g_name:>8s} {s['n']:4d} | "
            f"{s['diff']:+6.3f} [{s['ci95_lo']:+6.3f}, {s['ci95_hi']:+6.3f}] p={s['p_wilcoxon']:<7.2g}{star}| "
            f"{p['diff']:+6.4f} [{p['ci95_lo']:+6.4f}, {p['ci95_hi']:+6.4f}] | "
            f"{e['diff']:+6.4f} [{e['ci95_lo']:+6.4f}, {e['ci95_hi']:+6.4f}] | "
            f"{f['diff']:+6.3f} [{f['ci95_lo']:+6.3f}, {f['ci95_hi']:+6.3f}]"
        )


def main():
    ap = argparse.ArgumentParser(description="EXP06: Paired Bootstrap 95% CI & Wilcoxon test")
    ap.add_argument("--sys_a", required=True, help="Per-utterance metrics CSV for System A")
    ap.add_argument("--sys_b", required=True, help="Per-utterance metrics CSV for System B")
    ap.add_argument("--label_a", default="SystemA")
    ap.add_argument("--label_b", default="SystemB")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    rep = compare_systems(
        path_a=args.sys_a,
        path_b=args.sys_b,
        label_a=args.label_a,
        label_b=args.label_b,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print_report(rep)

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.out_csv:
        p = Path(args.out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for g_name, md in rep["groups"].items():
            for m in METRICS:
                d = md[m]
                rows.append(
                    {
                        "label_a": rep["label_a"],
                        "label_b": rep["label_b"],
                        "group": g_name,
                        "metric": m,
                        **d,
                    }
                )
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
