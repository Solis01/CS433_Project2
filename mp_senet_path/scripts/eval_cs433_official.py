"""
Official 4-Metric Evaluator & Team-Aligned Reporter for CS433_Project2 (seed=433) Split.

Must be invoked with an evaluation Python environment containing `pystoi`, `pesqc2`, and `pysepm`:
    PYTHONPATH="" "$EVAL_PY" scripts/eval_cs433_official.py ...

Exact 4 supervisor-spec metrics (100% identical to CS433_Project2/scripts/evaluate.py
and storm/scripts/eval_official_metrics.py):
  1. ESTOI  : pystoi.stoi(clean, enh, 16000, extended=True)
  2. PESQC2 : pesqc2.pesq(16000, clean, enh, 'wb')
  3. fwSSNR : pysepm.fwSNRseg(clean, enh, 16000)
  4. SI-SDR : exact sp-uhh/storm definition

Modes:
  A) Evaluate one enhanced WAV directory:
     --dataset {pvqd,libri,vbd} --system <name> --enhanced_dir <dir> --out_dir <dir>
     [--manifest_override <csv>] [--workers 4]
  B) Aggregate all evaluated CS433 systems + read-only CS433_Project2 teammate baselines
     (E0, E1, E2, E2b, C1, A1) into unified All / Pathological / Healthy / <0dB /
     8-diagnosis / balanced16 (4+4 vs 4+4) / cross-domain tables & speaker-level
     paired Bootstrap 95% CIs:
     --summarize_all --out_dir results/cs433_official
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

import numpy as np
import soundfile as sf
from scipy import stats

SR = 16000
METRICS = ("estoi", "pesqc2", "fwssnr", "si_sdr")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
STORM_ROOT = Path(os.environ.get("STORM_ROOT", str(REPO_ROOT / "moe_lora_storm")))
CS433_ROOT = Path(os.environ.get("CS433_ROOT", str(REPO_ROOT)))

DEFAULT_MANIFESTS = {
    "pvqd": PROJECT_ROOT / "data_cs433" / "pvqd_manifest_cs433.csv",
    "libri": STORM_ROOT / "datasets" / "libri_chime3_manifest.csv",
    "vbd": STORM_ROOT / "datasets" / "vbd_manifest.csv",
}

EXPECTED_N = {
    "pvqd": 264,
    "libri": 500,
    "vbd": 824,
}

# Read-only teammate baselines in CS433_Project2 (same seed=433 test split & 4 official metrics)
TEAMMATE_SYSTEMS = [
    ("teammate_E0_Teacher", "E0 Teacher (NCSN++M)", "e0", False),
    ("teammate_E1_FT", "E1 FT (NCSN++M, 3-seed)", "e1", True),
    ("teammate_E2_KD025", "E2 KD a=0.25 (3-seed)", "e2", True),
    ("teammate_E2b_HealthyKD", "E2b Healthy KD b=1 (3-seed)", "e2b", True),
    ("teammate_C1_Curriculum", "C1 FT+Curriculum (3-seed)", "c1", True),
    ("teammate_A1_NoiseAug", "A1 FT+NoiseAug (3-seed)", "a1", True),
]
TEAMMATE_SEEDS = (433, 434, 435)

_STOI_FN = None
_PESQC2_FN = None
_FWSNR_FN = None


def _load_pysepm_fwsnrseg():
    try:
        import pysepm  # type: ignore

        return pysepm.fwSNRseg
    except Exception:
        spec = importlib.util.find_spec("pysepm")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("pysepm is not installed in the active Python environment.")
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
    from pesqc2 import pesq as pesqc2_pesq  # type: ignore
    from pystoi import stoi  # type: ignore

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
    return float(
        10.0
        * np.log10(
            (float(np.dot(target, target)) + 1e-12)
            / (float(np.dot(noise, noise)) + 1e-12)
        )
    )


def _read_mono_16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=False)
    if sr != SR:
        raise ValueError(f"{path}: sr={sr}, expected {SR}")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.asarray(x, dtype=np.float64)


def _eval_one_utterance(task: Tuple[Dict[str, str], str]) -> Dict:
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
        "status": row.get("status", ""),
        "gender": row.get("gender", ""),
        "diag_group": row.get("diag_group", ""),
        "in_balanced16": row.get("in_balanced16", "0"),
        "length_s": f"{n / SR:.2f}",
        "estoi": v_estoi,
        "pesqc2": v_pesqc2,
        "fwssnr": v_fwsnr,
        "si_sdr": v_sisdr,
    }


def load_manifest_rows(manifest_path: Path, split: str = "tt") -> List[Dict[str, str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    return rows


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_score_csv(path: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["filename"]] = {m: float(r[m]) for m in METRICS}
    return out


def speaker_paired_bootstrap(
    diff_by_fn: Dict[str, float],
    spk_by_fn: Dict[str, str],
    draws: int = 1000,
    seed: int = 433,
) -> Tuple[float, float, float]:
    """Speaker-cluster paired bootstrap 95% CI (exact same rule as CS433_Project2)."""
    by_spk: Dict[str, List[float]] = defaultdict(list)
    for fn, val in diff_by_fn.items():
        if np.isfinite(val):
            by_spk[spk_by_fn[fn]].append(val)
    sums = np.array([sum(v) for v in by_spk.values()], dtype=np.float64)
    cnts = np.array([len(v) for v in by_spk.values()], dtype=np.float64)
    mean_val = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(draws, len(sums)))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def gap_speaker_bootstrap(
    scores_by_fn: Dict[str, float],
    meta_by_fn: Dict[str, Dict[str, str]],
    fns: List[str],
    draws: int = 1000,
    seed: int = 433,
) -> Tuple[float, float, float]:
    """Healthy minus Pathological gap with speaker-level bootstrap within each group."""
    rng = np.random.default_rng(seed)
    group_res = {}
    for st in ("healthy", "pathological"):
        by_spk: Dict[str, List[float]] = defaultdict(list)
        for fn in fns:
            if meta_by_fn[fn]["status"] == st and np.isfinite(scores_by_fn[fn]):
                by_spk[meta_by_fn[fn]["speaker_id"]].append(scores_by_fn[fn])
        sums = np.array([sum(v) for v in by_spk.values()], dtype=np.float64)
        cnts = np.array([len(v) for v in by_spk.values()], dtype=np.float64)
        idx = rng.integers(0, len(sums), size=(draws, len(sums)))
        group_res[st] = (
            float(sums.sum() / cnts.sum()),
            sums[idx].sum(axis=1) / cnts[idx].sum(axis=1),
        )
    diff_boot = group_res["healthy"][1] - group_res["pathological"][1]
    lo, hi = np.percentile(diff_boot, [2.5, 97.5])
    return group_res["healthy"][0] - group_res["pathological"][0], float(lo), float(hi)


def utterance_wilcoxon_p(vals_a: np.ndarray, vals_b: np.ndarray) -> float:
    mask = np.isfinite(vals_a) & np.isfinite(vals_b)
    d = vals_a[mask] - vals_b[mask]
    if len(d) < 2 or np.allclose(d, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def subset_means(scores: Dict[str, Dict[str, float]], fns: List[str]) -> Dict[str, float]:
    res = {}
    for m in METRICS:
        arr = np.array([scores[fn][m] for fn in fns], dtype=np.float64)
        res[m] = float(np.nanmean(arr))
    return res


def evaluate_system(
    dataset: str,
    system: str,
    enhanced_dir: Optional[Path],
    out_dir: Path,
    manifest_override: Optional[Path] = None,
    workers: int = 4,
    is_noisy_baseline: bool = False,
) -> Path:
    manifest_path = manifest_override if manifest_override else DEFAULT_MANIFESTS[dataset]
    rows = load_manifest_rows(manifest_path, split="tt")
    assert len(rows) > 0, f"No 'tt' rows found in {manifest_path}"

    tasks: List[Tuple[Dict[str, str], str]] = []
    for r in rows:
        if is_noisy_baseline:
            deg_p = Path(r["noisy_path"])
        else:
            assert enhanced_dir is not None
            deg_p = enhanced_dir / r["filename"]
        if not deg_p.is_file():
            raise FileNotFoundError(f"Missing audio for {system}: {deg_p}")
        tasks.append((r, str(deg_p)))

    t0 = time.time()
    n_workers = max(1, min(workers, len(tasks)))
    if n_workers == 1:
        _init_worker()
        results = [_eval_one_utterance(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            results = list(ex.map(_eval_one_utterance, tasks, chunksize=4))
    dt = time.time() - t0

    out_csv = out_dir / dataset / f"{system}.csv"
    write_csv(out_csv, results)

    scores = {r["filename"]: {m: float(r[m]) for m in METRICS} for r in results}
    fns_all = [r["filename"] for r in results]
    m_all = subset_means(scores, fns_all)
    print(
        f"[official-eval] {dataset}/{system} (n={len(results)}, {dt:.1f}s): "
        f"ESTOI={m_all['estoi']:.4f} | PESQC2={m_all['pesqc2']:.4f} | "
        f"fwSSNR={m_all['fwssnr']:.4f} | SI-SDR={m_all['si_sdr']:.4f} dB -> {out_csv}"
    )

    # Full PVQD CS433 split breakdown (skip detailed subsets in small smoke runs)
    if dataset == "pvqd" and len(results) == EXPECTED_N["pvqd"] and results[0].get("status"):
        meta = {r["filename"]: r for r in rows}
        fns_p = [fn for fn in fns_all if meta[fn]["status"] == "pathological"]
        fns_h = [fn for fn in fns_all if meta[fn]["status"] == "healthy"]
        fns_low = [fn for fn in fns_all if float(meta[fn]["snr_db"]) < 0.0]
        fns_b16 = [fn for fn in fns_all if meta[fn].get("in_balanced16") == "1"]
        fns_b16_p = [fn for fn in fns_b16 if meta[fn]["status"] == "pathological"]
        fns_b16_h = [fn for fn in fns_b16 if meta[fn]["status"] == "healthy"]

        mp = subset_means(scores, fns_p)
        mh = subset_means(scores, fns_h)
        ml = subset_means(scores, fns_low)
        gap_all, gap_lo, gap_hi = gap_speaker_bootstrap(
            {fn: scores[fn]["si_sdr"] for fn in fns_all}, meta, fns_all
        )
        print(
            f"  [PVQD-264] Pathological (n={len(fns_p)}): ESTOI={mp['estoi']:.4f} | "
            f"PESQC2={mp['pesqc2']:.4f} | fwSSNR={mp['fwssnr']:.4f} | SI-SDR={mp['si_sdr']:.4f} dB"
        )
        print(
            f"  [PVQD-264] Healthy      (n={len(fns_h)}): ESTOI={mh['estoi']:.4f} | "
            f"PESQC2={mh['pesqc2']:.4f} | fwSSNR={mh['fwssnr']:.4f} | SI-SDR={mh['si_sdr']:.4f} dB"
        )
        print(
            f"  [PVQD-264] Gap H-P SI-SDR = {gap_all:+.3f} dB [{gap_lo:+.3f}, {gap_hi:+.3f}] | "
            f"<0 dB (n={len(fns_low)}): SI-SDR={ml['si_sdr']:.4f} dB, PESQC2={ml['pesqc2']:.4f}"
        )
        if len(fns_b16) == 96:
            mb_all = subset_means(scores, fns_b16)
            mb_h = subset_means(scores, fns_b16_h)
            mb_p = subset_means(scores, fns_b16_p)
            bg, blo, bhi = gap_speaker_bootstrap(
                {fn: scores[fn]["si_sdr"] for fn in fns_b16}, meta, fns_b16
            )
            print(
                f"  [balanced16 n=96] All={mb_all['si_sdr']:.2f} | "
                f"Healthy={mb_h['si_sdr']:.2f} | Path={mb_p['si_sdr']:.2f} | "
                f"Gap H-P={bg:+.2f} [{blo:+.2f}, {bhi:+.2f}] | "
                f"Path ESTOI={mb_p['estoi']:.3f} | Path PESQC2={mb_p['pesqc2']:.2f}"
            )
    return out_csv


def load_teammate_pvqd_scores(fns_expected: set) -> Dict[str, Tuple[str, Dict[str, Dict[str, float]]]]:
    """Read-only load of CS433_Project2 teammate per-utterance official 4-metric scores."""
    loaded: Dict[str, Tuple[str, Dict[str, Dict[str, float]]]] = {}
    test_root = CS433_ROOT / "results" / "kuma" / "test-20261210"
    e0_candidates = list((CS433_ROOT / "results" / "kuma" / "p0-20261209.kSc3D5" / "e0-test").glob("*/scores.csv"))

    for sys_key, label, tm_key, is_3seed in TEAMMATE_SYSTEMS:
        if not is_3seed:
            if not e0_candidates:
                continue
            csv_paths = [e0_candidates[0]]
        else:
            csv_paths = []
            for sd in TEAMMATE_SEEDS:
                cands = list((test_root / f"{tm_key}-seed{sd}").glob("epoch-*/scores.csv"))
                if cands:
                    csv_paths.append(cands[0])
            if len(csv_paths) != len(TEAMMATE_SEEDS):
                continue

        per_seed = []
        for p in csv_paths:
            d = {}
            with p.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    d[r["filename"]] = {m: float(r[f"enhanced_{m}"]) for m in METRICS}
            if set(d.keys()) == fns_expected:
                per_seed.append(d)
        if len(per_seed) != len(csv_paths):
            continue

        avg_scores: Dict[str, Dict[str, float]] = {}
        for fn in fns_expected:
            avg_scores[fn] = {
                m: float(np.mean([sd_map[fn][m] for sd_map in per_seed])) for m in METRICS
            }
        loaded[sys_key] = (label, avg_scores)
    return loaded


def summarize_all(out_dir: Path, workers: int = 4):
    """Aggregate all evaluated CS433 systems + teammate baselines into Markdown & CSV tables."""
    pvqd_rows = load_manifest_rows(DEFAULT_MANIFESTS["pvqd"], split="tt")
    meta = {r["filename"]: r for r in pvqd_rows}
    fns_all = [r["filename"] for r in pvqd_rows]
    fns_p = [fn for fn in fns_all if meta[fn]["status"] == "pathological"]
    fns_h = [fn for fn in fns_all if meta[fn]["status"] == "healthy"]
    fns_low = [fn for fn in fns_all if float(meta[fn]["snr_db"]) < 0.0]
    fns_b16 = [fn for fn in fns_all if meta[fn]["in_balanced16"] == "1"]
    fns_b16_h = [fn for fn in fns_b16 if meta[fn]["status"] == "healthy"]
    fns_b16_p = [fn for fn in fns_b16 if meta[fn]["status"] == "pathological"]
    spk_of = {fn: meta[fn]["speaker_id"] for fn in fns_all}

    # Ensure B0_noisy exists on CS433 PVQD test
    b0_csv = out_dir / "pvqd" / "B0_noisy.csv"
    if not b0_csv.is_file():
        evaluate_system(
            "pvqd", "B0_noisy", None, out_dir, workers=workers, is_noisy_baseline=True
        )

    # Load all evaluated PVQD systems in out_dir/pvqd
    pvqd_dir = out_dir / "pvqd"
    our_systems: Dict[str, Dict[str, Dict[str, float]]] = {}
    if pvqd_dir.is_dir():
        for p in sorted(pvqd_dir.glob("*.csv")):
            sc = read_score_csv(p)
            if set(sc.keys()) == set(fns_all):
                our_systems[p.stem] = sc

    teammate_map = load_teammate_pvqd_scores(set(fns_all))

    # Sanity-check B0_noisy vs teammate E0 noisy_* columns if available
    e0_cands = list((CS433_ROOT / "results" / "kuma" / "p0-20261209.kSc3D5" / "e0-test").glob("*/scores.csv"))
    if "B0_noisy" in our_systems and e0_cands:
        with e0_cands[0].open("r", newline="", encoding="utf-8") as f:
            tm_noisy = {r["filename"]: r for r in csv.DictReader(f)}
        max_diffs = {}
        for m in METRICS:
            diffs = [
                abs(our_systems["B0_noisy"][fn][m] - float(tm_noisy[fn][f"noisy_{m}"]))
                for fn in fns_all
            ]
            max_diffs[m] = max(diffs)
        print(
            "[sanity] Max abs diff B0_noisy (ours) vs CS433_Project2 E0 noisy_*: "
            + ", ".join(f"{m}={v:.2e}" for m, v in max_diffs.items())
        )

    # Build unified ordered list: B0 -> teammate baselines -> our MP-SENet CS433 systems
    ordered: List[Tuple[str, str, Dict[str, Dict[str, float]]]] = []
    if "B0_noisy" in our_systems:
        ordered.append(("B0_noisy", "B0 Noisy", our_systems["B0_noisy"]))
    for sys_key, label, _, _ in TEAMMATE_SYSTEMS:
        if sys_key in teammate_map:
            ordered.append((sys_key, label, teammate_map[sys_key][1]))

    our_keys = [k for k in sorted(our_systems.keys()) if k != "B0_noisy"]
    for k in our_keys:
        ordered.append((k, k, our_systems[k]))

    # Tables: All, Pathological, Healthy, Balanced16
    rows_all, rows_path, rows_healthy, rows_b16 = [], [], [], []
    for sys_key, label, sc in ordered:
        ma = subset_means(sc, fns_all)
        mp = subset_means(sc, fns_p)
        mh = subset_means(sc, fns_h)
        ml = subset_means(sc, fns_low)
        g_all, glo, ghi = gap_speaker_bootstrap(
            {fn: sc[fn]["si_sdr"] for fn in fns_all}, meta, fns_all
        )
        rows_all.append(
            dict(
                system=sys_key,
                label=label,
                n=len(fns_all),
                estoi=round(ma["estoi"], 4),
                pesqc2=round(ma["pesqc2"], 4),
                fwssnr=round(ma["fwssnr"], 4),
                si_sdr=round(ma["si_sdr"], 4),
                low_snr_si_sdr=round(ml["si_sdr"], 4),
                low_snr_pesqc2=round(ml["pesqc2"], 4),
                gap_hp_si_sdr=round(g_all, 3),
                gap_lo=round(glo, 3),
                gap_hi=round(ghi, 3),
            )
        )
        rows_path.append(
            dict(
                system=sys_key,
                label=label,
                n=len(fns_p),
                estoi=round(mp["estoi"], 4),
                pesqc2=round(mp["pesqc2"], 4),
                fwssnr=round(mp["fwssnr"], 4),
                si_sdr=round(mp["si_sdr"], 4),
            )
        )
        rows_healthy.append(
            dict(
                system=sys_key,
                label=label,
                n=len(fns_h),
                estoi=round(mh["estoi"], 4),
                pesqc2=round(mh["pesqc2"], 4),
                fwssnr=round(mh["fwssnr"], 4),
                si_sdr=round(mh["si_sdr"], 4),
            )
        )
        mb_all = subset_means(sc, fns_b16)
        mb_h = subset_means(sc, fns_b16_h)
        mb_p = subset_means(sc, fns_b16_p)
        bg, blo, bhi = gap_speaker_bootstrap(
            {fn: sc[fn]["si_sdr"] for fn in fns_b16}, meta, fns_b16
        )
        rows_b16.append(
            dict(
                system=sys_key,
                label=label,
                all_si_sdr=round(mb_all["si_sdr"], 3),
                healthy_si_sdr=round(mb_h["si_sdr"], 3),
                path_si_sdr=round(mb_p["si_sdr"], 3),
                gap_hp=round(bg, 3),
                gap_lo=round(blo, 3),
                gap_hi=round(bhi, 3),
                path_estoi=round(mb_p["estoi"], 4),
                path_pesqc2=round(mb_p["pesqc2"], 4),
                path_fwssnr=round(mb_p["fwssnr"], 4),
                healthy_estoi=round(mb_h["estoi"], 4),
                healthy_pesqc2=round(mb_h["pesqc2"], 4),
            )
        )

    write_csv(out_dir / "summary_pvqd_all.csv", rows_all)
    write_csv(out_dir / "summary_pvqd_pathological.csv", rows_path)
    write_csv(out_dir / "summary_pvqd_healthy.csv", rows_healthy)
    write_csv(out_dir / "summary_balanced16.csv", rows_b16)

    # 8-diagnosis group SI-SDR table
    dgroups = sorted({meta[fn]["diag_group"] for fn in fns_all})
    diag_rows = []
    for dg in dgroups:
        dg_fns = [fn for fn in fns_all if meta[fn]["diag_group"] == dg]
        row = {"diag_group": dg, "n_files": len(dg_fns), "n_spks": len({meta[fn]["speaker_id"] for fn in dg_fns})}
        for sys_key, _, sc in ordered:
            row[sys_key] = round(subset_means(sc, dg_fns)["si_sdr"], 3)
        diag_rows.append(row)
    write_csv(out_dir / "summary_diag_groups.csv", diag_rows)

    # Cross-domain summary (Libri-CHiME3 tt + VBD-tt)
    cross_rows = []
    for ds in ("libri", "vbd"):
        ds_dir = out_dir / ds
        legacy_dir = PROJECT_ROOT / "results" / "official_metrics" / ds
        # Include any CS433-evaluated system + reuse Stage 0 zero-shot from legacy official_metrics
        seen_ds = set()
        candidates = []
        if ds_dir.is_dir():
            for p in sorted(ds_dir.glob("*.csv")):
                candidates.append((p.stem, p))
                seen_ds.add(p.stem)
        if legacy_dir.is_dir():
            for p in sorted(legacy_dir.glob("*.csv")):
                if p.stem in ("B0_noisy", "stage0_zeroshot_dns", "stage0_zeroshot_vb") and p.stem not in seen_ds:
                    candidates.append((p.stem, p))
        for name, p in candidates:
            sc = read_score_csv(p)
            if len(sc) == EXPECTED_N[ds]:
                m = subset_means(sc, list(sc.keys()))
                cross_rows.append(
                    dict(
                        dataset=ds,
                        system=name,
                        n=len(sc),
                        estoi=round(m["estoi"], 4),
                        pesqc2=round(m["pesqc2"], 4),
                        fwssnr=round(m["fwssnr"], 4),
                        si_sdr=round(m["si_sdr"], 4),
                    )
                )
    write_csv(out_dir / "summary_cross_domain.csv", cross_rows)

    # Paired Bootstrap CIs (speaker-level 1,000 draws + utterance Wilcoxon p)
    sys_lookup = {k: sc for k, _, sc in ordered}
    ci_pairs = []
    for k in our_keys:
        for ref_k in ("teammate_E1_FT", "teammate_E2b_HealthyKD", "teammate_A1_NoiseAug", "stage0_zeroshot_dns_cs433"):
            if ref_k in sys_lookup and k != ref_k:
                ci_pairs.append((k, ref_k))
    # Internal Stage ablations if present
    internal_pairs = [
        ("stage2_s2b_dynonly_mg_cs433", "stage1_s1b_metricgan_sisdr_cs433"),
        ("stage3_s3b_enroll_film_cs433_matched", "stage2_s2b_dynonly_mg_cs433"),
        ("stage3_s3b_enroll_film_cs433_matched", "stage3_s3b_enroll_film_cs433_blind"),
        ("stage3_s3b_enroll_film_cs433_matched", "stage3_s3b_enroll_film_cs433_mismatched"),
    ]
    for a, b in internal_pairs:
        if a in sys_lookup and b in sys_lookup and (a, b) not in ci_pairs:
            ci_pairs.append((a, b))

    ci_rows = []
    for a, b in ci_pairs:
        sa, sb = sys_lookup[a], sys_lookup[b]
        for sub_name, sub_fns in (
            ("all_264", fns_all),
            ("pathological_168", fns_p),
            ("healthy_96", fns_h),
            ("balanced16_path_48", fns_b16_p),
            ("balanced16_healthy_48", fns_b16_h),
            ("low_snr_74", fns_low),
        ):
            for m in ("si_sdr", "estoi", "pesqc2"):
                diff = {fn: sa[fn][m] - sb[fn][m] for fn in sub_fns}
                mean_d, lo, hi = speaker_paired_bootstrap(diff, spk_of)
                p_val = utterance_wilcoxon_p(
                    np.array([sa[fn][m] for fn in sub_fns]),
                    np.array([sb[fn][m] for fn in sub_fns]),
                )
                ci_rows.append(
                    dict(
                        sys_a=a,
                        sys_b=b,
                        subset=sub_name,
                        metric=m,
                        delta=round(mean_d, 4),
                        ci_lo=round(lo, 4),
                        ci_hi=round(hi, 4),
                        wilcoxon_p=f"{p_val:.3e}",
                    )
                )
    write_csv(out_dir / "paired_ci_summary.csv", ci_rows)

    # Render clean Markdown summary report
    md = [
        "# MP-SENet (CS433 seed=433 Split) Official 4-Metric Summary",
        "",
        "Metrics: **ESTOI** (`pystoi extended=True`), **PESQC2** (`pesqc2 wb`), **fwSSNR** (`pysepm.fwSNRseg`), **SI-SDR** (`sp-uhh/storm`).",
        "Split: PVQD-CHiME `seed=433` — test `n=264` (45 spks: Pathological `168 / 29`, Healthy `96 / 16`, `<0 dB` `74`) + shared `balanced16` (`96 / 16`: 4 HM + 4 HF + 4 PM + 4 PF).",
        "",
        "## 1. PVQD-test Pathological (168 clips / 29 spks) & Healthy (96 clips / 16 spks)",
        "",
        "| System | Path SI-SDR | Path ESTOI | Path PESQC2 | Path fwSSNR | Healthy SI-SDR | All SI-SDR (264) | `<0 dB` SI-SDR (74) | Gap H−P [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ra, rp, rh in zip(rows_all, rows_path, rows_healthy):
        md.append(
            f"| {ra['label']} | **{rp['si_sdr']:.2f}** | {rp['estoi']:.4f} | {rp['pesqc2']:.3f} | "
            f"{rp['fwssnr']:.2f} | {rh['si_sdr']:.2f} | {ra['si_sdr']:.2f} | "
            f"{ra['low_snr_si_sdr']:.2f} | {ra['gap_hp_si_sdr']:+.2f} [{ra['gap_lo']:+.2f}, {ra['gap_hi']:+.2f}] |"
        )

    md += [
        "",
        "## 2. Shared Balanced 16-Speaker Subset (`balanced16`, 96 clips: 4 HM + 4 HF + 4 PM + 4 PF)",
        "",
        "| System | All (96) | Healthy (48) | Pathological (48) | Gap H−P [95% CI] | Path ESTOI | Path PESQC2 | Path fwSSNR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rb in rows_b16:
        md.append(
            f"| {rb['label']} | {rb['all_si_sdr']:.2f} | {rb['healthy_si_sdr']:.2f} | "
            f"**{rb['path_si_sdr']:.2f}** | {rb['gap_hp']:+.2f} [{rb['gap_lo']:+.2f}, {rb['gap_hi']:+.2f}] | "
            f"{rb['path_estoi']:.4f} | {rb['path_pesqc2']:.3f} | {rb['path_fwssnr']:.2f} |"
        )

    if cross_rows:
        md += [
            "",
            "## 3. Cross-Domain Generalization (Libri-CHiME3 tt 500 & VBD-tt 824)",
            "",
            "| Dataset | System | n | ESTOI | PESQC2 | fwSSNR | SI-SDR (dB) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for rc in cross_rows:
            md.append(
                f"| {rc['dataset']} | {rc['system']} | {rc['n']} | "
                f"{rc['estoi']:.4f} | {rc['pesqc2']:.4f} | {rc['fwssnr']:.2f} | {rc['si_sdr']:.2f} |"
            )

    if ci_rows:
        md += [
            "",
            "## 4. Key Speaker-Level Paired Bootstrap 95% CIs (SI-SDR, dB)",
            "",
            "| Comparison (A − B) | Subset | ΔSI-SDR (dB) [95% CI] | Wilcoxon p |",
            "|---|---|---:|---:|",
        ]
        for rc in ci_rows:
            if rc["metric"] == "si_sdr" and rc["subset"] in ("pathological_168", "healthy_96", "balanced16_path_48", "all_264"):
                md.append(
                    f"| {rc['sys_a']} − {rc['sys_b']} | {rc['subset']} | "
                    f"{rc['delta']:+.3f} [{rc['ci_lo']:+.3f}, {rc['ci_hi']:+.3f}] | {rc['wilcoxon_p']} |"
                )

    md_path = out_dir / "summary_report.md"
    tmp_md = md_path.with_suffix(f".md.tmp.{os.getpid()}")
    tmp_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    os.replace(tmp_md, md_path)
    print(f"[summary] Wrote {md_path} ({len(ordered)} PVQD systems, {len(cross_rows)} cross-domain rows)")


def main():
    ap = argparse.ArgumentParser(description="CS433 Official 4-Metric Evaluator & Reporter")
    ap.add_argument("--dataset", choices=("pvqd", "libri", "vbd"), default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--enhanced_dir", default=None)
    ap.add_argument("--is_noisy_baseline", action="store_true")
    ap.add_argument("--manifest_override", default=None)
    ap.add_argument("--out_dir", default=str(PROJECT_ROOT / "results" / "cs433_official"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize_all", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.dataset and args.system:
        evaluate_system(
            dataset=args.dataset,
            system=args.system,
            enhanced_dir=Path(args.enhanced_dir) if args.enhanced_dir else None,
            out_dir=out_dir,
            manifest_override=Path(args.manifest_override) if args.manifest_override else None,
            workers=args.workers,
            is_noisy_baseline=args.is_noisy_baseline,
        )
    if args.summarize_all:
        summarize_all(out_dir=out_dir, workers=args.workers)
    if not (args.dataset and args.system) and not args.summarize_all:
        ap.error("Provide either (--dataset & --system) or --summarize_all")


if __name__ == "__main__":
    main()
