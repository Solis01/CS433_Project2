"""
EXP 04 - Dynamic LoRA-MoE enhancement + routing diagnostics.

Loads frozen B1 pretrained checkpoint + saved `moe_adapter.pt` (EMA-smoothed weights),
optionally composes an external EXP03 LoRA adapter via `add_lora_delta` (S1 baseline),
enhances every utterance in a manifest split, and logs per-utterance routing weights
(including `duration_s` to verify absence of length-based routing leakage).

Usage:
    python scripts/exp04_enhance_moe.py \
        --adapter checkpoints/exp04_vbd_moe_soft_e4_r2/moe_adapter.pt \
        --manifest datasets/vbd_manifest.csv --split tt \
        --enhanced_dir outputs/exp04_vbd_moe_soft_e4_r2/vbd_tt
"""

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
import torchaudio

from sgmse.compose import add_lora_delta
from sgmse.lora_moe import compute_routing_diagnostics, load_moe_adapter_into_model
from sgmse.util.other import pad_spec
from train_lora_moe import MoEDiscriminativeModel

SR = 16000


def parse_gate_fixed(spec: str, num_experts: int, device: torch.device) -> Optional[torch.Tensor]:
    spec = spec.strip().lower()
    if spec == "auto":
        return None
    if spec == "uniform":
        return torch.full((1, num_experts), 1.0 / num_experts, device=device)
    if spec == "zero":
        return torch.zeros((1, num_experts), device=device)
    if spec.isdigit():
        idx = int(spec)
        if not (0 <= idx < num_experts):
            raise ValueError(f"--gate_fixed {idx} out of range [0, {num_experts - 1}]")
        g = torch.zeros((1, num_experts), device=device)
        g[0, idx] = 1.0
        return g
    raise ValueError(f"Unsupported --gate_fixed='{spec}'. Use auto|uniform|zero|0..{num_experts - 1}.")


def build_moe_model(
    base_ckpt: str,
    adapter_path: str,
    device: torch.device,
    add_lora_path: Optional[str] = None,
    beta: float = 1.0,
):
    model = MoEDiscriminativeModel.load_from_checkpoint(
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

    payload = torch.load(adapter_path, map_location="cpu")
    _, _, info = load_moe_adapter_into_model(model, payload)

    if add_lora_path:
        comp = add_lora_delta(model, add_lora_path, beta=beta)
        print(
            f"[compose-S1] added {add_lora_path} (beta={beta}, layers={comp['num_layers_applied']}, "
            f"||dW||={comp['applied_delta_norm']:.4f}, enc_mod={comp['encoder_modified']})"
        )

    model = model.to(device)
    model.eval(no_ema=True)  # EMA weights were already materialized into base & adapter
    return model, info


@torch.no_grad()
def enhance_one(
    model: MoEDiscriminativeModel,
    y: torch.Tensor,
    gate_override: Optional[torch.Tensor] = None,
):
    """Single-utterance enhancement returning (x_hat: (1, T) CPU float32, gate: (E,) np.ndarray)."""
    norm_factor = max(float(y.abs().max().item()), 1e-8)
    T_orig = y.size(1)

    Y = torch.unsqueeze(model._forward_transform(model._stft((y / norm_factor).cuda())), 0)
    Y = pad_spec(Y)
    X_hat, g = model.forward_with_gate(Y, gate_override=gate_override)
    x_hat = model.to_audio(X_hat.squeeze(), T_orig)
    x_hat = (x_hat * norm_factor).reshape(1, -1).float().cpu()
    g_np = g.squeeze(0).float().cpu().numpy()
    return x_hat, g_np


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="EXP04: Enhance utterances with LoRA-MoE and log routing")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--adapter", required=True, help="path to moe_adapter.pt")
    ap.add_argument("--manifest", default="datasets/vbd_manifest.csv")
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--test_dir", default=None, help="fallback noisy dir if manifest path missing")
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--routing_csv", default=None,
                    help="default: <enhanced_dir>/../<split>_routing_log.csv")
    ap.add_argument("--gate_fixed", default="auto",
                    help="auto | uniform | zero | <expert_idx> (e.g. 0,1,2,3)")
    ap.add_argument("--add_lora", default=None,
                    help="optional EXP03 lora_adapter.pt for S1 additive composition")
    ap.add_argument("--beta", type=float, default=1.0, help="scaling for --add_lora (S1)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    routing_csv = (
        Path(args.routing_csv)
        if args.routing_csv
        else out_dir.parent / f"{args.split}_routing_log.csv"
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

    model, info = build_moe_model(
        base_ckpt=args.ckpt,
        adapter_path=args.adapter,
        device=device,
        add_lora_path=args.add_lora,
        beta=args.beta,
    )
    num_experts = info["num_experts"]
    gate_override = parse_gate_fixed(args.gate_fixed, num_experts, device)
    print(
        f"[model] MoE routing={info['routing']} E={num_experts} r={info['rank']} "
        f"gate_fixed={args.gate_fixed} | {len(rows)} '{args.split}' utterances"
    )

    fallback_dir = Path(args.test_dir) if args.test_dir else None
    log_rows = []
    weights_list, noise_list, snr_list, dur_list = [], [], [], []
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
        x_hat, g_np = enhance_one(model, y, gate_override=gate_override)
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
        entry.update(peak=f"{peak:.4f}", clipped=clipped, seconds=f"{dt:.3f}")
        log_rows.append(entry)

        weights_list.append(g_np)
        noise_list.append(r["noise_type"])
        snr_list.append(float(r["snr_db"]))
        dur_list.append(dur_s)

        if i % 50 == 0 or i == len(rows):
            print(
                f"[{i:4d}/{len(rows)}] {r['filename']}  {dur_s:4.2f}s  "
                f"top1=E{top1}  g={[round(float(v), 2) for v in g_np]}  H={norm_ent:.2f}"
            )

    write_csv(routing_csv, log_rows)

    diag = compute_routing_diagnostics(
        weights=np.stack(weights_list, axis=0),
        noise_labels=noise_list,
        snr_values=snr_list,
        durations_s=dur_list,
    )
    # Per-noise mean gate weights for interpretability table
    by_noise = defaultdict(list)
    for n_lbl, g_vec in zip(noise_list, weights_list):
        by_noise[n_lbl].append(g_vec)
    diag["mean_gate_by_noise"] = {
        k: [round(float(x), 4) for x in np.mean(v, axis=0)]
        for k, v in sorted(by_noise.items())
    }

    diag_path = routing_csv.with_name(routing_csv.stem + "_diagnostics.json")
    diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("\n================ Routing Diagnostics ================")
    print(f"  hard_usage         : {[round(x, 4) for x in diag['hard_usage']]}")
    print(f"  soft_usage         : {[round(x, 4) for x in diag['soft_usage']]}")
    print(f"  weight_std         : {[round(x, 4) for x in diag['weight_std']]}")
    print(f"  norm_entropy_sample: {diag['norm_entropy_sample']:.4f}  batch: {diag['norm_entropy_batch']:.4f}")
    print(f"  NMI(top1, noise)   : {diag.get('nmi_noise', float('nan')):.4f}")
    print(f"  NMI(top1, snr)     : {diag.get('nmi_snr', float('nan')):.4f}  "
          f"max|corr(g, snr)|={diag.get('max_abs_corr_snr', float('nan')):.4f}")
    print(f"  max|corr(g, dur)|  : {diag.get('max_abs_corr_duration', float('nan')):.4f}  "
          f"corr_dur={[round(x, 3) for x in diag.get('corr_duration', [])]}")
    if diag.get("max_abs_corr_duration", 0.0) > 0.25:
        print("  [WARN] Noticeable correlation between routing and utterance duration!")
    print("  mean_gate_by_noise :")
    for k, vals in diag["mean_gate_by_noise"].items():
        print(f"    {k:12s}: {vals}")

    print(f"\n[done] {len(log_rows)} files -> {out_dir}")
    print(f"[done] routing CSV -> {routing_csv}")
    print(f"[done] diagnostics -> {diag_path}")
    print(f"[done] wall time   -> {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
