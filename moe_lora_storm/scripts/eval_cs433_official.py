"""
Official 4-Metric Evaluator + Balanced 16-Speaker Analysis for CS433-Aligned STORM Pipeline.

Exact 4 metrics (supervisor spec):
  1. ESTOI  : pystoi.stoi(clean, enh, 16000, extended=True)
  2. PESQC2 : pesqc2.pesq(16000, clean, enh, 'wb')
  3. fwSSNR : pysepm.fwSNRseg(clean, enh, 16000)
  4. SI-SDR : sp-uhh/storm definition

Produces under `results/cs433_official_metrics/`:
  - `{pvqd,libri,vbd}/<system>_metrics.csv` (per-utterance with status/gender/diag_group/in_balanced16)
  - `summary_pvqd_full.csv`        (full CS433 test: n=264, 45 speakers)
  - `summary_pvqd_status.csv`      (Healthy n=96 / 16 spks vs Pathological n=168 / 29 spks)
  - `summary_pvqd_balanced16.csv`  (4M+4F Healthy vs 4M+4F Pathological = 16 spks / 96 utts,
                                    both Utterance-level AND Speaker-level + 95% Bootstrap CI)
  - `summary_pvqd_diag_group.csv`  (by diagnosis group, flagging other_disorder n=1 as non-statistical)
  - `summary_pvqd_snr_buckets.csv` (<0, [0,5), [5,10), >=10 dB)
  - `summary_cross_domain.csv`     (Block A vs Block B across PVQD-264, Bal16-H/P, Libri-500, VBD-824)
  - `gate_routing_by_status.json`  (CS433 DomainGate / 3-Way Router breakdown by healthy vs pathological)
  - `paired_bootstrap_ci.json`     (10,000x paired Bootstrap 95% CI + two-sided Wilcoxon p-values)
  - `summary_report.md`            (concise reviewer-grade markdown summary)

Usage:
    .venv_eval/bin/python scripts/eval_cs433_official.py --workers 8
    .venv_eval/bin/python scripts/eval_cs433_official.py --workers 8 --skip_existing
"""

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
import types
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from scipy import stats

SR = 16000
METRICS = ("estoi", "pesqc2", "fwssnr", "si_sdr")

_STOI_FN = None
_PESQC2_FN = None
_FWSNR_FN = None


def _load_pysepm_fwsnrseg():
    """Import exact pysepm.fwSNRseg, with package-safe fallback if optional SRMRpy isn't installed."""
    try:
        import pysepm  # type: ignore
        return pysepm.fwSNRseg
    except Exception:
        spec = importlib.util.find_spec("pysepm")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(
                "pysepm is not installed! Install with:\n"
                "  uv pip install --python .venv_eval/bin/python --no-deps "
                "https://github.com/schmiph2/pysepm/archive/master.zip"
            )
        pkg_dir = Path(list(spec.submodule_search_locations)[0])
        qm_path = pkg_dir / "qualityMeasures.py"
        util_path = pkg_dir / "util.py"
        if not qm_path.is_file():
            raise ImportError(f"Could not find {qm_path}")

        if "pesq" not in sys.modules and importlib.util.find_spec("pesq") is None:
            stub = types.ModuleType("pesq")
            stub.pesq = None
            sys.modules["pesq"] = stub

        pkg = types.ModuleType("pysepm")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["pysepm"] = pkg

        if util_path.is_file():
            u_spec = importlib.util.spec_from_file_location("pysepm.util", str(util_path))
            assert u_spec is not None and u_spec.loader is not None
            u_mod = importlib.util.module_from_spec(u_spec)
            sys.modules["pysepm.util"] = u_mod
            u_spec.loader.exec_module(u_mod)

        q_spec = importlib.util.spec_from_file_location("pysepm.qualityMeasures", str(qm_path))
        assert q_spec is not None and q_spec.loader is not None
        q_mod = importlib.util.module_from_spec(q_spec)
        sys.modules["pysepm.qualityMeasures"] = q_mod
        q_spec.loader.exec_module(q_mod)
        pkg.fwSNRseg = q_mod.fwSNRseg
        return q_mod.fwSNRseg


def _init_worker():
    global _STOI_FN, _PESQC2_FN, _FWSNR_FN
    if _STOI_FN is not None and _PESQC2_FN is not None and _FWSNR_FN is not None:
        return
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from pystoi import stoi  # type: ignore
    from pesqc2 import pesq as pesqc2_pesq  # type: ignore

    _STOI_FN = stoi
    _PESQC2_FN = pesqc2_pesq
    _FWSNR_FN = _load_pysepm_fwsnrseg()


def si_sdr_storm(ref: np.ndarray, deg: np.ndarray) -> float:
    """Exact SI-SDR definition from sp-uhh/storm (sgmse/util/other.py)."""
    ref = np.asarray(ref, dtype=np.float64)
    deg = np.asarray(deg, dtype=np.float64)
    denom = float(np.dot(ref, ref)) + 1e-12
    alpha = float(np.dot(deg, ref)) / denom
    target = alpha * ref
    noise = deg - target
    return float(10.0 * np.log10((float(np.dot(target, target)) + 1e-12) / (float(np.dot(noise, noise)) + 1e-12)))


def _read_mono_16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=False)
    if sr != SR:
        raise ValueError(f"{path}: sr={sr}, expected {SR}")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.asarray(x, dtype=np.float64)


def _eval_one_utterance(task: Tuple[Dict, str]) -> Dict:
    row, deg_path = task
    if _STOI_FN is None:
        _init_worker()
    clean = _read_mono_16k(row["clean_path"])
    deg = _read_mono_16k(deg_path)
    n = min(len(clean), len(deg))
    c = clean[:n]
    d = deg[:n]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v_estoi = float(_STOI_FN(c, d, SR, extended=True))
        except Exception:
            v_estoi = float("nan")
        try:
            v_pesqc2 = float(_PESQC2_FN(SR, c, d, "wb"))
        except Exception:
            v_pesqc2 = float("nan")
        try:
            v_fwsnr = float(_FWSNR_FN(c, d, SR))
        except Exception:
            v_fwsnr = float("nan")
        v_sisdr = si_sdr_storm(c, d)

    return {
        "filename": row["filename"],
        "speaker_id": row.get("speaker_id", ""),
        "noise_type": row.get("noise_type", ""),
        "snr_db": row.get("snr_db", ""),
        "length_s": f"{n / SR:.2f}",
        "estoi": v_estoi,
        "pesqc2": v_pesqc2,
        "fwssnr": v_fwsnr,
        "si_sdr": v_sisdr,
    }

# ---------------------------------------------------------------------------
# CS433 System Registry (Block A: zero VBD training | Block B: VBD-trained)
# Format: (system_name, block, trainable_params_str, pvqd_dir, libri_dir, vbd_dir, libri_cache_csv, vbd_cache_csv)
# ---------------------------------------------------------------------------
SYSTEMS = [
    # Block A: No VBD training (100% zero-shot on VBD-tt)
    (
        "B0_noisy", "A", "0",
        "datasets/pvqd_split_cs433/audio/tt/noisy",
        "datasets/libri_chime3/audio/tt/noisy",
        "datasets/vbd_16k/audio/tt/noisy",
        "results/official_metrics/libri/B0_noisy_metrics.csv",
        "results/official_metrics/vbd/B0_noisy_metrics.csv",
    ),
    (
        "B1_pretrained", "A", "0 (0%)",
        "outputs/cs433/b1_pretrained/pvqd_tt",
        "outputs/exp06_libri/b1",
        "outputs/exp04_vbd_b1/tt",
        "results/official_metrics/libri/B1_pretrained_metrics.csv",
        "results/official_metrics/vbd/B1_pretrained_metrics.csv",
    ),
    (
        "EXP02_FullFT_cs433", "A", "27.34M (100%)",
        "outputs/cs433/exp02_fullft/pvqd_tt",
        "outputs/cs433/exp02_fullft/libri_tt",
        "outputs/cs433/exp02_fullft/vbd_tt",
        None, None,
    ),
    (
        "EXP03_all_r4_cs433", "A", "429k (1.57%)",
        "outputs/cs433/exp03_all_r4/pvqd_tt",
        "outputs/cs433/exp03_all_r4/libri_tt",
        "outputs/cs433/exp03_all_r4/vbd_tt",
        None, None,
    ),
    (
        "EXP08_DA1_noise_cs433", "A", "429k (1.57%)",
        "outputs/cs433/exp08_da1_noise/pvqd_tt",
        "outputs/cs433/exp08_da1_noise/libri_tt",
        "outputs/cs433/exp08_da1_noise/vbd_tt",
        None, None,
    ),
    (
        "EXP07C_matched_cs433", "A", "776k (2.84%)",
        "outputs/cs433/exp07c_matched/pvqd_tt",
        None, None, None, None,
    ),
    (
        "EXP07C_wrong_spk_cs433", "A", "776k (2.84%)",
        "outputs/cs433/exp07c_wrong_speaker/pvqd_tt",
        None, None, None, None,
    ),
    (
        "EXP07C_zero_cond_cs433", "A", "776k (2.84%)",
        "outputs/cs433/exp07c_zero_cond/pvqd_tt",
        "outputs/cs433/exp07c_zero_cond/libri_tt",
        "outputs/cs433/exp07c_zero_cond/vbd_tt",
        None, None,
    ),
    (
        "O1_B1_multi2way_lora_cs433", "A", "430k (1.57%)",
        "outputs/cs433/o1_b1_multi2way_lora/pvqd_tt",
        "outputs/cs433/o1_b1_multi2way_lora/libri_tt",
        "outputs/cs433/o1_b1_multi2way_lora/vbd_tt",
        None, None,
    ),
    # Block B: Includes VBD training (VBD-tt is in-domain / incremental vs VBD-MoE base)
    (
        "EXP04_Single_r8", "B", "538.6k (1.97%)",
        "outputs/cs433/exp04_single_r8/pvqd_tt",
        "outputs/exp06_libri/exp04_single_r8",
        "outputs/exp04_vbd_single_lora_r8/vbd_tt",
        "results/official_metrics/libri/EXP04_Single_r8_metrics.csv",
        "results/official_metrics/vbd/EXP04_Single_r8_metrics.csv",
    ),
    (
        "EXP04_MoE_soft", "B", "541.7k (1.98%)",
        "outputs/cs433/exp04_moe_soft/pvqd_tt",
        "outputs/exp06_libri/exp04_moe_soft",
        "outputs/exp04_vbd_moe_soft_e4_r2_lr3e-4/vbd_tt",
        "results/official_metrics/libri/EXP04_MoE_soft_metrics.csv",
        "results/official_metrics/vbd/EXP04_MoE_soft_metrics.csv",
    ),
    (
        "EXP04_MoE_top2", "B", "541.7k (1.98%)",
        "outputs/cs433/exp04_moe_top2/pvqd_tt",
        "outputs/exp06_libri/exp04_moe_top2",
        "outputs/exp04_vbd_moe_top2_e4_r2_lr3e-4/vbd_tt",
        "results/official_metrics/libri/EXP04_MoE_top2_metrics.csv",
        "results/official_metrics/vbd/EXP04_MoE_top2_metrics.csv",
    ),
    (
        "O1_3Way_lora_cs433", "B", "973k (3.56%)",
        "outputs/cs433/o1_3way_lora/pvqd_tt",
        "outputs/cs433/o1_3way_lora/libri_tt",
        "outputs/cs433/o1_3way_lora/vbd_tt",
        None, None,
    ),
    (
        "O1_3Way_da1_cs433", "B", "973k (3.56%)",
        "outputs/cs433/o1_3way_da1/pvqd_tt",
        "outputs/cs433/o1_3way_da1/libri_tt",
        "outputs/cs433/o1_3way_da1/vbd_tt",
        None, None,
    ),
]

PAIRED_TESTS = [
    ("EXP03_all_r4_cs433", "EXP02_FullFT_cs433", "PEFT_vs_FullFT"),
    ("EXP08_DA1_noise_cs433", "EXP03_all_r4_cs433", "DA1_vs_LoRA"),
    ("EXP08_DA1_noise_cs433", "EXP02_FullFT_cs433", "DA1_vs_FullFT"),
    ("EXP07C_matched_cs433", "EXP02_FullFT_cs433", "EXP07C_vs_FullFT"),
    ("EXP07C_matched_cs433", "EXP08_DA1_noise_cs433", "EXP07C_vs_DA1"),
    ("EXP07C_matched_cs433", "EXP07C_wrong_spk_cs433", "EXP07C_matched_vs_wrong_spk"),
    ("EXP07C_matched_cs433", "EXP07C_zero_cond_cs433", "EXP07C_matched_vs_zero_cond"),
    ("EXP04_MoE_top2", "EXP04_Single_r8", "MoE_top2_vs_Single_r8"),
    ("O1_3Way_lora_cs433", "EXP03_all_r4_cs433", "O1_3Way_lora_vs_LoRA"),
    ("O1_3Way_da1_cs433", "EXP08_DA1_noise_cs433", "O1_3Way_da1_vs_DA1"),
]


def load_manifest(path: str, split: str = "tt") -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    return rows


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_metric_csv(path: Path) -> List[Dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for m in METRICS:
            r[m] = float(r[m])
    return rows


def evaluate_or_load_system(
    ds_key: str,
    sys_name: str,
    manifest_rows: List[Dict],
    enh_dir_str: Optional[str],
    cache_csv_str: Optional[str],
    out_csv: Path,
    workers: int,
    skip_existing: bool,
) -> Optional[List[Dict]]:
    expected_n = len(manifest_rows)
    by_fn_meta = {r["filename"]: r for r in manifest_rows}

    # 1) Reuse already generated output CSV if --skip_existing
    if skip_existing and out_csv.is_file():
        rows = read_metric_csv(out_csv)
        if len(rows) == expected_n and all(np.isfinite(r[m]) for r in rows for m in METRICS):
            print(f"  [reuse-out] {ds_key:5s} | {sys_name:28s} (n={len(rows)})")
            return rows

    # 2) Reuse pre-computed official metric CSV for unchanged Libri/VBD zero-retrain baselines
    if cache_csv_str is not None and Path(cache_csv_str).is_file():
        rows = read_metric_csv(Path(cache_csv_str))
        if len(rows) == expected_n and all(np.isfinite(r[m]) for r in rows for m in METRICS):
            write_csv(out_csv, rows)
            print(f"  [reuse-old] {ds_key:5s} | {sys_name:28s} <- {cache_csv_str}")
            return rows

    if not enh_dir_str:
        return None
    enh_dir = Path(enh_dir_str)
    if not enh_dir.is_dir():
        print(f"  [skip]      {ds_key:5s} | {sys_name:28s} (missing {enh_dir})")
        return None

    missing = [r["filename"] for r in manifest_rows if not (enh_dir / r["filename"]).is_file()]
    if missing:
        print(f"  [skip]      {ds_key:5s} | {sys_name:28s} ({len(missing)}/{expected_n} missing in {enh_dir})")
        return None

    t0 = time.time()
    tasks = [(r, str(enh_dir / r["filename"])) for r in manifest_rows]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            raw_rows = list(ex.map(_eval_one_utterance, tasks, chunksize=8))
    else:
        _init_worker()
        raw_rows = [_eval_one_utterance(t) for t in tasks]

    # Attach CS433 metadata columns if present in manifest
    enriched = []
    for rr in raw_rows:
        meta = by_fn_meta[rr["filename"]]
        row = {
            "filename": rr["filename"],
            "speaker_id": rr["speaker_id"],
            "noise_type": rr["noise_type"],
            "snr_db": rr["snr_db"],
            "length_s": rr["length_s"],
        }
        for col in ("status", "gender", "diag_group", "diagnosis", "in_balanced16"):
            if col in meta:
                row[col] = meta[col]
        for m in METRICS:
            row[m] = rr[m]
        enriched.append(row)

    n_nan = sum(not np.isfinite(r[m]) for r in enriched for m in METRICS)
    write_csv(out_csv, enriched)
    dt = time.time() - t0
    means = {m: float(np.nanmean([r[m] for r in enriched])) for m in METRICS}
    print(
        f"  [eval]      {ds_key:5s} | {sys_name:28s} | n={len(enriched):3d} nan={n_nan} ({dt:4.1f}s) | "
        f"ESTOI={means['estoi']:.4f} PESQC2={means['pesqc2']:.4f} "
        f"fwSSNR={means['fwssnr']:.3f} SI-SDR={means['si_sdr']:.3f}"
    )
    return enriched


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 433) -> Tuple[float, float, float]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(vals))
    if len(vals) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def paired_bootstrap_and_wilcoxon(
    a_rows: List[Dict],
    b_rows: List[Dict],
    subset_fns: Optional[set] = None,
    n_boot: int = 10000,
    seed: int = 433,
) -> Dict:
    map_a = {r["filename"]: r for r in a_rows}
    map_b = {r["filename"]: r for r in b_rows}
    fns = sorted(set(map_a.keys()) & set(map_b.keys()))
    if subset_fns is not None:
        fns = [fn for fn in fns if fn in subset_fns]
    if not fns:
        return {"n": 0}
    out = {"n": len(fns)}
    rng = np.random.default_rng(seed)
    for m in METRICS:
        va = np.array([map_a[fn][m] for fn in fns], dtype=np.float64)
        vb = np.array([map_b[fn][m] for fn in fns], dtype=np.float64)
        diff = va - vb
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boots = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        if np.allclose(diff, 0.0):
            p_val = 1.0
        else:
            p_val = float(stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        out[m] = {
            "mean_a": round(float(va.mean()), 4),
            "mean_b": round(float(vb.mean()), 4),
            "diff": round(float(diff.mean()), 4),
            "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4),
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "wilcoxon_p": float(f"{p_val:.3e}"),
        }
    return out


def summarize_subset(rows: List[Dict], n_boot: int = 10000) -> Dict:
    """Compute both utterance-level and speaker-level statistics for a subset of rows."""
    n_utts = len(rows)
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)
    n_spks = len(by_spk)

    res = {"n_utts": n_utts, "n_spks": n_spks}
    for m in METRICS:
        u_vals = np.array([r[m] for r in rows], dtype=np.float64)
        s_vals = np.array([np.mean([x[m] for x in v]) for v in by_spk.values()], dtype=np.float64)
        u_mean, u_lo, u_hi = bootstrap_mean_ci(u_vals, n_boot=n_boot)
        s_mean, s_lo, s_hi = bootstrap_mean_ci(s_vals, n_boot=n_boot)
        res[f"{m}_utt_mean"] = round(u_mean, 4)
        res[f"{m}_utt_std"] = round(float(np.std(u_vals, ddof=1)) if n_utts > 1 else 0.0, 4)
        res[f"{m}_utt_ci95"] = f"[{u_lo:.4f}, {u_hi:.4f}]"
        res[f"{m}_spk_mean"] = round(s_mean, 4)
        res[f"{m}_spk_std"] = round(float(np.std(s_vals, ddof=1)) if n_spks > 1 else 0.0, 4)
        res[f"{m}_spk_ci95"] = f"[{s_lo:.4f}, {s_hi:.4f}]"
    return res


def snr_bucket(snr_val: float) -> str:
    if snr_val < 0.0:
        return "<0_dB"
    if snr_val < 5.0:
        return "0_to_5_dB"
    if snr_val < 10.0:
        return "5_to_10_dB"
    return ">=10_dB"


def analyze_cs433_gate_by_status(pvqd_manifest: List[Dict], gate_dir: Path) -> Optional[Dict]:
    """Check whether CS433 DomainGate / 3-Way Router separates PVQD healthy vs pathological speakers."""
    if not gate_dir.is_dir():
        return None
    meta = {r["filename"]: r for r in pvqd_manifest}
    out = {}

    for tag, fname in (
        ("two_way_libri_only", "gamma_2way_pvqd_tt.csv"),
        ("two_way_multi_healthy", "gamma_2way_multi_healthy_pvqd_tt.csv"),
    ):
        p = gate_dir / fname
        if not p.is_file():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        groups = defaultdict(list)
        for r in rows:
            m = meta[r["filename"]]
            g = float(r["gamma"])
            groups["all"].append(g)
            groups[f"status_{m['status']}"].append(g)
            if m.get("in_balanced16") == "1":
                groups[f"bal16_{m['status']}_{m['gender']}"].append(g)
        out[tag] = {
            k: {
                "n": len(v),
                "mean_gamma": round(float(np.mean(v)), 4),
                "frac_ge_05": round(float(np.mean(np.asarray(v) >= 0.5)), 4),
                "frac_gt_095": round(float(np.mean(np.asarray(v) > 0.95)), 4),
            }
            for k, v in sorted(groups.items())
        }

    p3 = gate_dir / "router_3way_pvqd_tt.csv"
    if p3.is_file():
        with p3.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        groups = defaultdict(list)
        for r in rows:
            m = meta[r["filename"]]
            pred = int(r["pred_class"])
            groups["all"].append(pred)
            groups[f"status_{m['status']}"].append(pred)
            if m.get("in_balanced16") == "1":
                groups[f"bal16_{m['status']}_{m['gender']}"].append(pred)
        out["three_way_router"] = {
            k: {
                "n": len(v),
                "pred_b1": int(sum(x == 0 for x in v)),
                "pred_vbd_moe": int(sum(x == 1 for x in v)),
                "pred_pvqd": int(sum(x == 2 for x in v)),
                "rate_pvqd": round(float(np.mean(np.asarray(v) == 2)), 4),
            }
            for k, v in sorted(groups.items())
        }
    return out or None


def main():
    ap = argparse.ArgumentParser(description="CS433 Official 4-Metric + Balanced-16 Evaluator")
    ap.add_argument("--pvqd_manifest", default="datasets/pvqd_manifest_cs433.csv")
    ap.add_argument("--libri_manifest", default="datasets/libri_chime3_manifest.csv")
    ap.add_argument("--vbd_manifest", default="datasets/vbd_manifest.csv")
    ap.add_argument("--gate_dir", default="checkpoints/cs433_exp06_domain_gate")
    ap.add_argument("--out_dir", default="results/cs433_official_metrics")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pvqd_rows_man = load_manifest(args.pvqd_manifest, "tt")
    libri_rows_man = load_manifest(args.libri_manifest, "tt")
    vbd_rows_man = load_manifest(args.vbd_manifest, "tt")
    print(f"[manifests] PVQD-CS433 tt={len(pvqd_rows_man)} | Libri tt={len(libri_rows_man)} | VBD tt={len(vbd_rows_man)}")

    results: Dict[str, Dict[str, List[Dict]]] = {"pvqd": {}, "libri": {}, "vbd": {}}
    sys_meta = {}

    for name, block, params_str, pvqd_d, libri_d, vbd_d, libri_c, vbd_c in SYSTEMS:
        sys_meta[name] = {"block": block, "params": params_str}
        r_p = evaluate_or_load_system(
            "pvqd", name, pvqd_rows_man, pvqd_d, None,
            out_dir / "pvqd" / f"{name}_metrics.csv", args.workers, args.skip_existing,
        )
        if r_p is not None:
            results["pvqd"][name] = r_p

        r_l = evaluate_or_load_system(
            "libri", name, libri_rows_man, libri_d, libri_c,
            out_dir / "libri" / f"{name}_metrics.csv", args.workers, args.skip_existing,
        )
        if r_l is not None:
            results["libri"][name] = r_l

        r_v = evaluate_or_load_system(
            "vbd", name, vbd_rows_man, vbd_d, vbd_c,
            out_dir / "vbd" / f"{name}_metrics.csv", args.workers, args.skip_existing,
        )
        if r_v is not None:
            results["vbd"][name] = r_v

    # ------------------------------------------------------------------
    # Build summary tables on PVQD-CS433
    # ------------------------------------------------------------------
    full_rows = []
    status_rows = []
    bal16_rows = []
    diag_rows = []
    snr_rows = []
    cross_rows = []

    for name, block, params_str, *_ in SYSTEMS:
        if name not in results["pvqd"]:
            continue
        pr = results["pvqd"][name]

        # 1) Full PVQD-CS433 (n=264)
        st_full = summarize_subset(pr, n_boot=args.n_boot)
        full_rows.append({"block": block, "system": name, "params": params_str, **st_full})

        # 2) Full Healthy vs Pathological
        for st_lbl in ("healthy", "pathological"):
            sub = [r for r in pr if r["status"] == st_lbl]
            status_rows.append({"block": block, "system": name, "group": st_lbl, **summarize_subset(sub, n_boot=args.n_boot)})

        # 3) Balanced-16 Subset (4 cells + 2 pooled groups + all 16)
        bal = [r for r in pr if str(r.get("in_balanced16")) == "1"]
        bal_groups = [
            ("Healthy_M", [r for r in bal if r["status"] == "healthy" and r["gender"] == "M"]),
            ("Healthy_F", [r for r in bal if r["status"] == "healthy" and r["gender"] == "F"]),
            ("Path_M", [r for r in bal if r["status"] == "pathological" and r["gender"] == "M"]),
            ("Path_F", [r for r in bal if r["status"] == "pathological" and r["gender"] == "F"]),
            ("Healthy_bal8", [r for r in bal if r["status"] == "healthy"]),
            ("Path_bal8", [r for r in bal if r["status"] == "pathological"]),
            ("Balanced16_all", bal),
        ]
        bal_cache = {}
        for g_lbl, sub in bal_groups:
            s_dict = summarize_subset(sub, n_boot=args.n_boot)
            bal_cache[g_lbl] = s_dict
            bal16_rows.append({"block": block, "system": name, "cell": g_lbl, **s_dict})

        # 4) Diagnosis group breakdown
        by_dg = defaultdict(list)
        for r in pr:
            by_dg[r["diag_group"]].append(r)
        for dg, sub in sorted(by_dg.items()):
            note = "n=1_non_statistical" if len(sub) < 5 else ""
            diag_rows.append({"block": block, "system": name, "diag_group": dg, "note": note, **summarize_subset(sub, n_boot=args.n_boot)})

        # 5) SNR buckets
        by_snr = defaultdict(list)
        for r in pr:
            by_snr[snr_bucket(float(r["snr_db"]))].append(r)
        for bkt in ("<0_dB", "0_to_5_dB", "5_to_10_dB", ">=10_dB"):
            sub = by_snr.get(bkt, [])
            if sub:
                snr_rows.append({"block": block, "system": name, "snr_bucket": bkt, **summarize_subset(sub, n_boot=args.n_boot)})

        # 6) Cross-domain table row
        crow = {
            "block": block,
            "system": name,
            "params": params_str,
            "pvqd264_estoi": st_full["estoi_utt_mean"],
            "pvqd264_pesqc2": st_full["pesqc2_utt_mean"],
            "pvqd264_fwssnr": st_full["fwssnr_utt_mean"],
            "pvqd264_sisdr": st_full["si_sdr_utt_mean"],
            "bal16_H_sisdr": bal_cache["Healthy_bal8"]["si_sdr_utt_mean"],
            "bal16_P_sisdr": bal_cache["Path_bal8"]["si_sdr_utt_mean"],
            "bal16_H_pesqc2": bal_cache["Healthy_bal8"]["pesqc2_utt_mean"],
            "bal16_P_pesqc2": bal_cache["Path_bal8"]["pesqc2_utt_mean"],
        }
        for ds_k, prefix in (("libri", "libri500"), ("vbd", "vbd824")):
            if name in results[ds_k]:
                rr = results[ds_k][name]
                for m in METRICS:
                    crow[f"{prefix}_{m}"] = round(float(np.mean([x[m] for x in rr])), 4)
            else:
                for m in METRICS:
                    crow[f"{prefix}_{m}"] = ""
        cross_rows.append(crow)

    write_csv(out_dir / "summary_pvqd_full.csv", full_rows)
    write_csv(out_dir / "summary_pvqd_status.csv", status_rows)
    write_csv(out_dir / "summary_pvqd_balanced16.csv", bal16_rows)
    write_csv(out_dir / "summary_pvqd_diag_group.csv", diag_rows)
    write_csv(out_dir / "summary_pvqd_snr_buckets.csv", snr_rows)
    write_csv(out_dir / "summary_cross_domain.csv", cross_rows)

    # ------------------------------------------------------------------
    # Paired Bootstrap 95% CIs + Wilcoxon p-values
    # ------------------------------------------------------------------
    bal16_all_fns = {r["filename"] for r in pvqd_rows_man if str(r.get("in_balanced16")) == "1"}
    bal16_h_fns = {r["filename"] for r in pvqd_rows_man if str(r.get("in_balanced16")) == "1" and r["status"] == "healthy"}
    bal16_p_fns = {r["filename"] for r in pvqd_rows_man if str(r.get("in_balanced16")) == "1" and r["status"] == "pathological"}
    low_snr_fns = {r["filename"] for r in pvqd_rows_man if float(r["snr_db"]) < 0.0}

    paired_report = {}
    for sys_a, sys_b, label in PAIRED_TESTS:
        if sys_a in results["pvqd"] and sys_b in results["pvqd"]:
            paired_report[label] = {
                "compare": f"{sys_a} - {sys_b}",
                "pvqd_all_264": paired_bootstrap_and_wilcoxon(results["pvqd"][sys_a], results["pvqd"][sys_b], None, args.n_boot),
                "pvqd_low_snr": paired_bootstrap_and_wilcoxon(results["pvqd"][sys_a], results["pvqd"][sys_b], low_snr_fns, args.n_boot),
                "bal16_all_96": paired_bootstrap_and_wilcoxon(results["pvqd"][sys_a], results["pvqd"][sys_b], bal16_all_fns, args.n_boot),
                "bal16_healthy_48": paired_bootstrap_and_wilcoxon(results["pvqd"][sys_a], results["pvqd"][sys_b], bal16_h_fns, args.n_boot),
                "bal16_path_48": paired_bootstrap_and_wilcoxon(results["pvqd"][sys_a], results["pvqd"][sys_b], bal16_p_fns, args.n_boot),
            }
    (out_dir / "paired_bootstrap_ci.json").write_text(json.dumps(paired_report, indent=2), encoding="utf-8")

    # Gate breakdown by PVQD healthy vs pathological
    gate_status = analyze_cs433_gate_by_status(pvqd_rows_man, Path(args.gate_dir))
    if gate_status is not None:
        (out_dir / "gate_routing_by_status.json").write_text(json.dumps(gate_status, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Concise Reviewer-Grade Markdown Summary
    # ------------------------------------------------------------------
    md = [
        "# STORM CS433-Aligned Official 4-Metric Evaluation Summary",
        "",
        "Metrics: `ESTOI` (`pystoi extended=True`), `PESQC2` (`pesqc2 wb`), `fwSSNR` (`pysepm.fwSNRseg`), `SI-SDR` (STORM).",
        "Split: CS433_Project2 `seed=433` (`tr=206 spks / 1230`, `cv=45 spks / 269`, `tt=45 spks / 264`).",
        "Balanced-16 subset: 4M+4F healthy vs 4M+4F pathological (`16 spks / 96 utts`, identical to `mp_senet_path`).",
        "",
        "## 1. Cross-Domain Summary (Block A: No VBD training | Block B: VBD-trained)",
        "",
        "| Block | System | Params | PVQD-264 ESTOI / PESQC2 / fwSSNR / SI-SDR | Bal16-H SI-SDR | Bal16-P SI-SDR | Libri-500 SI-SDR | VBD-824 SI-SDR |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in cross_rows:
        p_str = f"{r['pvqd264_estoi']:.4f} / {r['pvqd264_pesqc2']:.4f} / {r['pvqd264_fwssnr']:.2f} / {r['pvqd264_sisdr']:.2f}"
        l_str = f"{r['libri500_si_sdr']:.2f}" if r["libri500_si_sdr"] != "" else "—"
        v_str = f"{r['vbd824_si_sdr']:.2f}" if r["vbd824_si_sdr"] != "" else "—"
        md.append(
            f"| {r['block']} | `{r['system']}` | {r['params']} | {p_str} | "
            f"{r['bal16_H_sisdr']:.2f} | {r['bal16_P_sisdr']:.2f} | {l_str} | {v_str} |"
        )

    md.extend([
        "",
        "## 2. Balanced-16 Subset Breakdown (4M+4F Healthy vs 4M+4F Pathological, Utterance / Speaker Mean)",
        "",
        "| System | Healthy_M (4sp/24u) SI-SDR (utt / spk) | Healthy_F (4sp/24u) SI-SDR (utt / spk) | Path_M (4sp/24u) SI-SDR (utt / spk) | Path_F (4sp/24u) SI-SDR (utt / spk) | Healthy_bal8 (8sp/48u) | Path_bal8 (8sp/48u) | Path − Healthy |",
        "|---|---|---|---|---|---|---|---:|",
    ])
    by_sys_bal = defaultdict(dict)
    for r in bal16_rows:
        by_sys_bal[r["system"]][r["cell"]] = r
    for name, *_ in SYSTEMS:
        if name not in by_sys_bal:
            continue
        b = by_sys_bal[name]
        hm = f"{b['Healthy_M']['si_sdr_utt_mean']:.2f} / {b['Healthy_M']['si_sdr_spk_mean']:.2f}"
        hf = f"{b['Healthy_F']['si_sdr_utt_mean']:.2f} / {b['Healthy_F']['si_sdr_spk_mean']:.2f}"
        pm = f"{b['Path_M']['si_sdr_utt_mean']:.2f} / {b['Path_M']['si_sdr_spk_mean']:.2f}"
        pf = f"{b['Path_F']['si_sdr_utt_mean']:.2f} / {b['Path_F']['si_sdr_spk_mean']:.2f}"
        hb = f"{b['Healthy_bal8']['si_sdr_utt_mean']:.2f} ({b['Healthy_bal8']['pesqc2_utt_mean']:.3f})"
        pb = f"{b['Path_bal8']['si_sdr_utt_mean']:.2f} ({b['Path_bal8']['pesqc2_utt_mean']:.3f})"
        delta = b["Path_bal8"]["si_sdr_utt_mean"] - b["Healthy_bal8"]["si_sdr_utt_mean"]
        md.append(f"| `{name}` | {hm} | {hf} | {pm} | {pf} | {hb} | {pb} | {delta:+.2f} |")

    md.extend([
        "",
        "## 3. Paired Bootstrap 95% CI & Wilcoxon p-values (PVQD-CS433 n=264)",
        "",
        "| Comparison | ΔESTOI [95% CI] (p) | ΔPESQC2 [95% CI] (p) | ΔfwSSNR [95% CI] (p) | ΔSI-SDR [95% CI] (p) |",
        "|---|---|---|---|---|",
    ])
    for lbl, d in paired_report.items():
        x = d["pvqd_all_264"]
        if x.get("n", 0) == 0:
            continue
        cols = []
        for m in METRICS:
            v = x[m]
            cols.append(f"{v['diff']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}] ({v['wilcoxon_p']:.1e})")
        md.append(f"| `{d['compare']}` | " + " | ".join(cols) + " |")

    (out_dir / "summary_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[done] All CS433 official metrics & Balanced-16 reports saved -> {out_dir}")


if __name__ == "__main__":
    main()
