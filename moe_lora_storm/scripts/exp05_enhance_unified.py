"""
EXP 05 - S3-Gated Unified Model Enhancement + Routing & DomainGate Diagnostics.

Loads frozen B1 + frozen EXP04 VBD-MoE + EXP05 PathologyResidual (`path_residual.pt`)
+ EXP05 1D DomainGate (`domain_gate.pt`), enhances every utterance in a manifest split
(VBD-tt or PVQD-tt), and logs both MoE expert gates `g0..g3` AND pathology domain gate
`gamma` (with SNR-stratified and duration-correlation diagnostics).

Usage:
    python scripts/exp05_enhance_unified.py \
        --s3_dir checkpoints/exp05_s3_gated_soft_r4 \
        --manifest datasets/vbd_manifest.csv --split tt \
        --enhanced_dir outputs/exp05_s3_gated_soft_r4/vbd_tt_auto

    python scripts/exp05_enhance_unified.py \
        --s3_dir checkpoints/exp05_s3_gated_soft_r4 \
        --manifest datasets/pvqd_manifest.csv --split tt \
        --gamma_fixed 1.0 \
        --enhanced_dir outputs/exp05_s3_gated_soft_r4/pvqd_tt_gamma1
"""

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torchaudio

from sgmse.lora_moe import compute_routing_diagnostics, load_moe_adapter_into_model
from sgmse.s3_gated import (
    attach_s3_gated,
    load_domain_gate_into_model,
    load_path_residual_into_model,
)
from sgmse.util.other import pad_spec
from scripts.exp04_enhance_moe import parse_gate_fixed, write_csv
from train_exp05_s3_gated import (
    S3GatedDiscriminativeModel,
    safe_pearson,
    snr_bucket_pvqd,
)

SR = 16000


def parse_gamma_fixed(spec: str, device: torch.device) -> Optional[torch.Tensor]:
    spec_s = spec.strip().lower()
    if spec_s == "auto":
        return None
    try:
        val = float(spec_s)
    except ValueError as exc:
        raise ValueError(f"Unsupported --gamma_fixed='{spec}'. Use 'auto' or a float in [0, 1].") from exc
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"--gamma_fixed must be in [0, 1], got {val}")
    return torch.full((1, 1), val, dtype=torch.float32, device=device)


def build_unified_model(
    base_ckpt: str,
    moe_adapter_path: str,
    path_residual_path: str,
    domain_gate_path: str,
    device: torch.device,
) -> Tuple[S3GatedDiscriminativeModel, Dict, Dict]:
    model = S3GatedDiscriminativeModel.load_from_checkpoint(
        base_ckpt,
        map_location="cpu",
        base_dir=".",
        batch_size=1,
        num_workers=0,
        num_eval_files=0,
        lr=1e-4,
        strict=True,
    )
    if not model._error_loading_ema:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))

    moe_payload = torch.load(moe_adapter_path, map_location="cpu")
    _, _, moe_info = load_moe_adapter_into_model(model, moe_payload)

    path_payload = torch.load(path_residual_path, map_location="cpu")
    p_cfg = path_payload["config"]
    _, _, s3_info = attach_s3_gated(
        model,
        r=int(p_cfg["path_rank"]),
        alpha=float(p_cfg["path_alpha"]),
        dropout=float(p_cfg.get("path_dropout", 0.05)),
        train_domain_gate=False,
    )
    load_path_residual_into_model(model, path_payload)

    gate_payload = torch.load(domain_gate_path, map_location="cpu")
    load_domain_gate_into_model(model, gate_payload)

    model.step1_force_gamma_one = False
    model = model.to(device)
    model.eval(no_ema=True)
    return model, moe_info, s3_info


@torch.no_grad()
def enhance_one_unified(
    model: S3GatedDiscriminativeModel,
    y: torch.Tensor,
    device: torch.device,
    gate_override: Optional[torch.Tensor] = None,
    gamma_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, np.ndarray, float, float]:
    """Single-utterance enhancement returning (x_hat, g_np, gamma_val, domain_logit)."""
    norm_factor = max(float(y.abs().max().item()), 1e-8)
    T_orig = y.size(1)

    Y = torch.unsqueeze(model._forward_transform(model._stft((y / norm_factor).to(device))), 0)
    Y = pad_spec(Y)
    X_hat, g, gamma = model.forward_unified(
        Y,
        gate_override=gate_override,
        gamma_override=gamma_override,
    )
    d_logit = (
        float(model._last_domain_logit.squeeze().item())
        if getattr(model, "_last_domain_logit", None) is not None
        else float("nan")
    )
    x_hat = model.to_audio(X_hat.squeeze(), T_orig)
    x_hat = (x_hat * norm_factor).reshape(1, -1).float().cpu()
    g_np = g.squeeze(0).float().cpu().numpy()
    gamma_val = float(gamma.squeeze().item())
    return x_hat, g_np, gamma_val, d_logit


def main():
    ap = argparse.ArgumentParser(description="EXP05: Enhance utterances with S3-Gated Unified Model")
    ap.add_argument("--s3_dir", default=None, help="Directory with s3_gated_config.json (auto-resolves paths)")
    ap.add_argument("--ckpt", default=None, help="Base B1 checkpoint (overrides s3_gated_config.json)")
    ap.add_argument("--moe_adapter", default=None, help="Frozen VBD-MoE moe_adapter.pt")
    ap.add_argument("--path_residual", default=None, help="EXP05 path_residual.pt")
    ap.add_argument("--domain_gate", default=None, help="EXP05 domain_gate.pt")

    ap.add_argument("--manifest", required=True, help="datasets/vbd_manifest.csv or datasets/pvqd_manifest.csv")
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--test_dir", default=None, help="Fallback noisy dir if manifest path missing")
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument(
        "--routing_csv",
        default=None,
        help="Default: <enhanced_dir>/../<enhanced_dir.name>_routing_log.csv",
    )
    ap.add_argument("--gate_fixed", default="auto", help="auto | uniform | zero | 0..E-1")
    ap.add_argument("--gamma_fixed", default="auto", help="auto | 0 | 1 | <float in [0,1]>")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    # Resolve paths from --s3_dir if provided
    cfg = {}
    if args.s3_dir:
        cfg_p = Path(args.s3_dir) / "s3_gated_config.json"
        if not cfg_p.is_file():
            raise SystemExit(f"Missing {cfg_p}")
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))

    base_ckpt = args.ckpt or cfg.get("base_ckpt", "checkpoints/wsj0_chime3_ncsnppm.ckpt")
    moe_adapter = args.moe_adapter or cfg.get("moe_adapter")
    path_residual = args.path_residual or cfg.get("path_residual")
    domain_gate = args.domain_gate or cfg.get("domain_gate")
    if not (moe_adapter and path_residual and domain_gate):
        raise SystemExit(
            "Provide --s3_dir OR all three of --moe_adapter, --path_residual, --domain_gate."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    routing_csv = (
        Path(args.routing_csv)
        if args.routing_csv
        else out_dir.parent / f"{out_dir.name}_routing_log.csv"
    )

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"No rows with split={args.split} in {args.manifest}")

    if args.limit and args.limit < len(rows):
        idx = np.linspace(0, len(rows) - 1, args.limit).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]
        print(f"[data] limit mode -> {len(rows)} utterances")

    model, moe_info, s3_info = build_unified_model(
        base_ckpt=base_ckpt,
        moe_adapter_path=moe_adapter,
        path_residual_path=path_residual,
        domain_gate_path=domain_gate,
        device=device,
    )
    num_experts = moe_info["num_experts"]
    gate_override = parse_gate_fixed(args.gate_fixed, num_experts, device)
    gamma_override = parse_gamma_fixed(args.gamma_fixed, device)

    print(
        f"[model] S3-Gated | VBD-MoE routing={moe_info['routing']} E={num_experts} r={moe_info['rank']} | "
        f"PathLoRA r={s3_info['path_rank']} | unified={s3_info['total_unified_adapter_params']:,} "
        f"({s3_info['total_unified_pct']:.3f}%)"
    )
    print(
        f"[eval]  manifest={args.manifest} split={args.split} (n={len(rows)}) | "
        f"gate_fixed={args.gate_fixed} gamma_fixed={args.gamma_fixed}"
    )

    fallback_dir = Path(args.test_dir) if args.test_dir else None
    log_rows = []
    weights_list, gamma_list, logit_list = [], [], []
    noise_list, snr_list, dur_list = [], [], []
    t_all = time.time()

    for i, r in enumerate(rows, 1):
        noisy_p = Path(r["noisy_path"])
        if not noisy_p.is_file() and fallback_dir is not None:
            noisy_p = fallback_dir / r["filename"]
        if not noisy_p.is_file():
            raise SystemExit(f"Missing noisy audio: {noisy_p}")

        dst = out_dir / r["filename"]
        y, sr = torchaudio.load(str(noisy_p))
        assert sr == SR, f"{noisy_p.name}: sr={sr}, expected {SR}"
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()
        dur_s = y.size(1) / float(SR)

        t0 = time.time()
        x_hat, g_np, gamma_val, d_logit = enhance_one_unified(
            model,
            y,
            device=device,
            gate_override=gate_override,
            gamma_override=gamma_override,
        )
        dt = time.time() - t0

        assert torch.isfinite(x_hat).all(), f"{noisy_p.name}: non-finite output"
        if x_hat.size(1) != y.size(1):
            pad = y.size(1) - x_hat.size(1)
            x_hat = (
                torch.nn.functional.pad(x_hat, (0, pad))
                if pad > 0
                else x_hat[:, : y.size(1)]
            )

        peak = float(x_hat.abs().max())
        clipped = int((x_hat.abs() > 1.0).sum())
        if not (args.skip_existing and dst.is_file()):
            torchaudio.save(str(dst), x_hat.clamp(-1.0, 1.0), SR)

        top1 = int(np.argmax(g_np))
        gc = np.clip(g_np, 1e-12, 1.0)
        norm_ent = float(-np.sum(gc * np.log(gc)) / math.log(num_experts))

        entry = {
            "filename": r["filename"],
            "speaker_id": r["speaker_id"],
            "noise_type": r["noise_type"],
            "snr_db": r["snr_db"],
            "duration_s": f"{dur_s:.3f}",
            "top1_expert": top1,
            "norm_entropy": f"{norm_ent:.4f}",
        }
        for e in range(num_experts):
            entry[f"g{e}"] = f"{g_np[e]:.5f}"
        entry.update(
            gamma=f"{gamma_val:.5f}",
            domain_logit=f"{d_logit:.4f}",
            peak=f"{peak:.4f}",
            clipped=clipped,
            seconds=f"{dt:.3f}",
        )
        log_rows.append(entry)

        weights_list.append(g_np)
        gamma_list.append(gamma_val)
        logit_list.append(d_logit)
        noise_list.append(r["noise_type"])
        snr_list.append(float(r["snr_db"]))
        dur_list.append(dur_s)

        if i % 50 == 0 or i == len(rows):
            print(
                f"[{i:4d}/{len(rows)}] {r['filename']}  {dur_s:4.2f}s  "
                f"top1=E{top1}  g={[round(float(v), 2) for v in g_np]}  "
                f"gamma={gamma_val:.3f} (logit={d_logit:+.2f})"
            )

    write_csv(routing_csv, log_rows)

    diag = compute_routing_diagnostics(
        weights=np.stack(weights_list, axis=0),
        noise_labels=noise_list,
        snr_values=snr_list,
        durations_s=dur_list,
    )
    by_noise_g = defaultdict(list)
    by_noise_gam = defaultdict(list)
    for n_lbl, g_vec, gv in zip(noise_list, weights_list, gamma_list):
        by_noise_g[n_lbl].append(g_vec)
        by_noise_gam[n_lbl].append(gv)

    diag["mean_gate_by_noise"] = {
        k: [round(float(x), 4) for x in np.mean(v, axis=0)]
        for k, v in sorted(by_noise_g.items())
    }

    gam_arr = np.asarray(gamma_list, dtype=np.float64)
    snr_arr = np.asarray(snr_list, dtype=np.float64)
    dur_arr = np.asarray(dur_list, dtype=np.float64)

    # SNR-stratified gamma (exact bins for discrete VBD SNRs; 4 standard buckets for continuous PVQD SNRs)
    unique_snrs = sorted(set(round(s, 2) for s in snr_list))
    by_snr_gam = defaultdict(list)
    if len(unique_snrs) <= 8:
        for s, gv in zip(snr_list, gamma_list):
            by_snr_gam[f"{s:.1f} dB"].append(gv)
        snr_keys = sorted(by_snr_gam.keys(), key=lambda x: float(x.split()[0]))
    else:
        for s, gv in zip(snr_list, gamma_list):
            by_snr_gam[snr_bucket_pvqd(s)].append(gv)
        snr_keys = [k for k in ("<0 dB", "0-5 dB", "5-10 dB", ">=10 dB") if k in by_snr_gam]

    diag["gamma_mode"] = args.gamma_fixed
    diag["gate_mode"] = args.gate_fixed
    diag["gamma_stats"] = {
        "mean": round(float(gam_arr.mean()), 4),
        "std": round(float(gam_arr.std()), 4),
        "min": round(float(gam_arr.min()), 4),
        "p05": round(float(np.percentile(gam_arr, 5)), 4),
        "p50": round(float(np.percentile(gam_arr, 50)), 4),
        "p95": round(float(np.percentile(gam_arr, 95)), 4),
        "max": round(float(gam_arr.max()), 4),
        "frac_ge_05": round(float((gam_arr >= 0.5).mean()), 4),
    }
    diag["gamma_corr_duration_s"] = round(safe_pearson(gam_arr, dur_arr), 4)
    diag["gamma_corr_snr_db"] = round(safe_pearson(gam_arr, snr_arr), 4)
    diag["mean_gamma_by_noise"] = {
        k: round(float(np.mean(v)), 4) for k, v in sorted(by_noise_gam.items())
    }
    diag["mean_gamma_by_snr"] = {
        k: round(float(np.mean(by_snr_gam[k])), 4) for k in snr_keys
    }

    diag_path = routing_csv.with_name(routing_csv.stem + "_diagnostics.json")
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    gs = diag["gamma_stats"]
    print("\n================ Unified S3-Gated Diagnostics ================")
    print(f"  MoE hard_usage     : {[round(x, 4) for x in diag['hard_usage']]}")
    print(f"  MoE soft_usage     : {[round(x, 4) for x in diag['soft_usage']]}")
    print(f"  MoE max|corr(g,d)| : {diag.get('max_abs_corr_duration', float('nan')):.4f}")
    print(
        f"  DomainGate gamma   : mean={gs['mean']:.4f} std={gs['std']:.4f} "
        f"[p05={gs['p05']:.4f}, p50={gs['p50']:.4f}, p95={gs['p95']:.4f}] frac>=0.5={gs['frac_ge_05']:.4f}"
    )
    print(
        f"  corr(gamma, dur)   : {diag['gamma_corr_duration_s']:+.4f}  |  "
        f"corr(gamma, snr)={diag['gamma_corr_snr_db']:+.4f}"
    )
    print(f"  gamma by SNR       : {diag['mean_gamma_by_snr']}")
    print(f"  gamma by noise     : {diag['mean_gamma_by_noise']}")

    print(f"\n[done] {len(log_rows)} files -> {out_dir}")
    print(f"[done] routing CSV -> {routing_csv}")
    print(f"[done] diagnostics -> {diag_path}")
    print(f"[done] wall time   -> {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
