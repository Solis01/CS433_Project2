"""
EXP 06 (Step 3) - Controlled Routing Ablations for Trained EXP04 LoRA-MoE Models.

Isolates genuine input-dependent routing contribution from multi-expert capacity /
sparsity effects without modifying any EXP01-05 files.

Supported ablation modes (`--ablation_mode`):
  - `permuted`   : Derangement permutation of the real per-utterance gate vectors from
                   `--ref_routing_csv` across utterances (zero self-matches). Preserves
                   EXACT sparsity, expert marginal usage, and weight distribution while
                   destroying utterance->expert correspondence!
  - `top2_equal` : Keeps each utterance's exact predicted top-2 expert indices from
                   `--ref_routing_csv`, sets their weights to [0.5, 0.5] and others to 0.0.
                   Separates "selecting the right expert pair" from "relative weighting".
  - `uniform`    : Fixed [1/E, ..., 1/E] across all E experts.

Usage:
    python scripts/exp06_routing_ablation.py \
        --adapter checkpoints/exp04_vbd_moe_top2_e4_r2_lr3e-4/moe_adapter.pt \
        --ref_routing_csv outputs/exp04_vbd_moe_top2_e4_r2_lr3e-4/pvqd_tt_routing_log.csv \
        --manifest datasets/pvqd_manifest.csv --split tt \
        --ablation_mode permuted --seed 42 \
        --enhanced_dir outputs/exp06_step3_ablation/top2_pvqd_permuted
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torchaudio

from scripts.exp04_enhance_moe import build_moe_model, enhance_one, write_csv

SR = 16000


def make_derangement(n: int, seed: int) -> np.ndarray:
    """Deterministic permutation with zero fixed points (perm[i] != i for all i)."""
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    rng = np.random.RandomState(seed)
    for _ in range(1000):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm
    # Fallback cyclic shift by random offset in [1, n-1]
    shift = int(rng.randint(1, n))
    return (np.arange(n) + shift) % n


def load_ref_gates(ref_csv: str, num_experts: int) -> Dict[str, np.ndarray]:
    gates: Dict[str, np.ndarray] = {}
    with open(ref_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vec = np.array([float(r[f"g{e}"]) for e in range(num_experts)], dtype=np.float32)
            gates[r["filename"]] = vec
    if not gates:
        raise SystemExit(f"No rows in reference routing CSV: {ref_csv}")
    return gates


def build_ablation_gates(
    filenames: List[str],
    ref_gates: Dict[str, np.ndarray],
    num_experts: int,
    mode: str,
    seed: int,
) -> Tuple[List[np.ndarray], List[str]]:
    """Returns (applied_gates, source_filenames) aligned with `filenames`."""
    missing = [fn for fn in filenames if fn not in ref_gates]
    if missing:
        raise SystemExit(f"{len(missing)} filenames missing from ref_routing_csv, e.g. {missing[:3]}")

    orig_list = [ref_gates[fn] for fn in filenames]
    n = len(filenames)

    if mode == "permuted":
        perm = make_derangement(n, seed=seed)
        applied = [orig_list[j].copy() for j in perm]
        sources = [filenames[j] for j in perm]
        # Verify exact marginal preservation & zero self-matches
        assert all(src != fn for src, fn in zip(sources, filenames)), "Derangement fixed point!"
        orig_mean = np.mean(orig_list, axis=0)
        app_mean = np.mean(applied, axis=0)
        assert np.allclose(orig_mean, app_mean, atol=1e-6), "Marginal usage mismatch!"
        return applied, sources

    if mode == "top2_equal":
        applied = []
        for g in orig_list:
            top2 = np.argsort(g)[-2:]
            g_eq = np.zeros(num_experts, dtype=np.float32)
            g_eq[top2] = 0.5
            applied.append(g_eq)
        return applied, list(filenames)

    if mode == "uniform":
        u = np.full(num_experts, 1.0 / num_experts, dtype=np.float32)
        return [u.copy() for _ in range(n)], ["uniform"] * n

    raise ValueError(f"Unsupported ablation_mode: {mode}")


def main():
    ap = argparse.ArgumentParser(description="EXP06 Step 3: Controlled Routing Ablation")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--adapter", required=True, help="Path to trained EXP04 moe_adapter.pt")
    ap.add_argument("--ref_routing_csv", required=True, help="Original routed CSV from EXP04 eval")
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--test_dir", default="datasets/pvqd_split/audio/tt/noisy")
    ap.add_argument(
        "--ablation_mode",
        required=True,
        choices=("permuted", "top2_equal", "uniform"),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--log_csv", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.log_csv) if args.log_csv else out_dir.parent / f"{out_dir.name}_ablation_log.csv"

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: r["filename"])
    if args.limit and args.limit < len(rows):
        idx = np.linspace(0, len(rows) - 1, args.limit).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]

    model, info = build_moe_model(
        base_ckpt=args.ckpt,
        adapter_path=args.adapter,
        device=device,
    )
    num_experts = info["num_experts"]
    ref_gates = load_ref_gates(args.ref_routing_csv, num_experts)
    filenames = [r["filename"] for r in rows]
    applied_gates, source_fns = build_ablation_gates(
        filenames=filenames,
        ref_gates=ref_gates,
        num_experts=num_experts,
        mode=args.ablation_mode,
        seed=args.seed,
    )

    print(
        f"[ablation] mode={args.ablation_mode} seed={args.seed} | "
        f"MoE={info['routing']} E={num_experts} r={info['rank']} | n={len(rows)}"
    )

    fallback_dir = Path(args.test_dir) if args.test_dir else None
    log_rows = []
    t_all = time.time()

    for i, (r, g_app, src_fn) in enumerate(zip(rows, applied_gates, source_fns), 1):
        noisy_p = Path(r["noisy_path"])
        if not noisy_p.is_file() and fallback_dir is not None:
            noisy_p = fallback_dir / r["filename"]
        if not noisy_p.is_file():
            raise SystemExit(f"Missing noisy audio: {noisy_p}")

        y, sr = torchaudio.load(str(noisy_p))
        assert sr == SR, f"{noisy_p.name}: sr={sr}, expected {SR}"
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()

        g_tensor = torch.from_numpy(g_app).unsqueeze(0).to(device)
        t0 = time.time()
        x_hat, g_used = enhance_one(model, y, gate_override=g_tensor)
        dt = time.time() - t0

        assert torch.isfinite(x_hat).all(), f"{noisy_p.name}: non-finite output"
        assert np.allclose(g_used, g_app, atol=1e-5), f"Gate override mismatch: {g_used} vs {g_app}"

        if x_hat.size(1) != y.size(1):
            pad = y.size(1) - x_hat.size(1)
            x_hat = (
                torch.nn.functional.pad(x_hat, (0, pad))
                if pad > 0
                else x_hat[:, : y.size(1)]
            )

        dst = out_dir / r["filename"]
        torchaudio.save(str(dst), x_hat.clamp(-1.0, 1.0), SR)

        g_orig = ref_gates[r["filename"]]
        entry = {
            "filename": r["filename"],
            "speaker_id": r["speaker_id"],
            "noise_type": r["noise_type"],
            "snr_db": r["snr_db"],
            "ablation_mode": args.ablation_mode,
            "gate_source": src_fn,
        }
        for e in range(num_experts):
            entry[f"orig_g{e}"] = f"{g_orig[e]:.5f}"
        for e in range(num_experts):
            entry[f"g{e}"] = f"{g_used[e]:.5f}"
        entry["seconds"] = f"{dt:.3f}"
        log_rows.append(entry)

        if i % 50 == 0 or i == len(rows):
            print(
                f"[{i:4d}/{len(rows)}] {r['filename']}  "
                f"orig={[round(float(v), 2) for v in g_orig]} -> "
                f"used={[round(float(v), 2) for v in g_used]}"
            )

    write_csv(log_csv, log_rows)
    print(f"[done] {len(log_rows)} files -> {out_dir} ({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()
