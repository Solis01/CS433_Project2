"""
EXP 07 - Voice-Conditioned LoRA-FiLM Enhancement & Controlled Personalization Ablation.

Loads frozen B1 + saved `voice_film_adapter.pt`, enhances every utterance in a split,
and supports three rigorous evaluation modes (`--eval_mode`):
  - `matched`       : Blind noisy WavLM (for blind models) OR deterministic same-speaker
                      different-sentence clean enrollment (u_{(k+1)%K} for enroll models).
  - `wrong_speaker` : Anti-cheating control pairing speaker s with another random speaker's
                      clean enrollment clip (proves genuine patient-specific conditioning!).
  - `zero_cond`     : Disables FiLM completely (cond_mask=0 -> z_voice=0, LoRA-only baseline).

Usage:
    python scripts/exp07_enhance_film.py \
        --adapter checkpoints/exp07_film_enroll_r4/voice_film_adapter.pt \
        --manifest datasets/pvqd_manifest.csv --split tt --eval_mode matched \
        --enhanced_dir outputs/exp07_film_enroll_r4/pvqd_tt_matched
"""

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torchaudio

from sgmse.util.other import pad_spec
from sgmse.voice_film import load_exp07_adapter_into_model
from scripts.exp04_enhance_moe import write_csv
from scripts.exp07_extract_wavlm_cache import extract_wavlm_layers_pooled, load_wavlm_base
from train_exp07_voice_film import VoiceFilmDiscriminativeModel

torch.autograd.set_detect_anomaly(False)

SR = 16000


def build_exp07_model(base_ckpt: str, adapter_path: str, device: torch.device):
    model = VoiceFilmDiscriminativeModel.load_from_checkpoint(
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
    _, _, info = load_exp07_adapter_into_model(model, payload)
    info["cond_mode"] = payload["config"].get("cond_mode", "enroll")
    model = model.to(device)
    model.eval(no_ema=True)
    return model, info


@torch.no_grad()
def enhance_one_film(
    model: VoiceFilmDiscriminativeModel,
    y: torch.Tensor,
    ssl_stats: torch.Tensor,
    cond_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    norm_factor = max(float(y.abs().max().item()), 1e-8)
    T_orig = y.size(1)
    Y = torch.unsqueeze(model._forward_transform(model._stft((y / norm_factor).to(device))), 0)
    Y = pad_spec(Y)
    X_hat = model(
        Y,
        ssl_stats=ssl_stats.unsqueeze(0).to(device),
        cond_mask=cond_mask.to(device),
    )
    x_hat = model.to_audio(X_hat.squeeze(), T_orig)
    return (x_hat * norm_factor).reshape(1, -1).float().cpu()


def main():
    ap = argparse.ArgumentParser(description="EXP07: Enhance with Voice-Conditioned LoRA-FiLM")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--adapter", required=True, help="Path to voice_film_adapter.pt")
    ap.add_argument("--wavlm_cache", default="datasets/pvqd_wavlm_l1to6_cache.pt")
    ap.add_argument("--ssl_cache_dir", default="checkpoints/ssl_cache")
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--split", default="tt", choices=("tr", "cv", "tt"))
    ap.add_argument("--test_dir", default="datasets/pvqd_split/audio/tt/noisy")
    ap.add_argument("--eval_mode", default="matched", choices=("matched", "wrong_speaker", "zero_cond"))
    ap.add_argument("--enhanced_dir", required=True)
    ap.add_argument("--log_csv", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--allow_single_utt_fallback",
        action="store_true",
        help="If a speaker has <2 utterances in the split (e.g. PT123 in CS433 test), fall back to zero_cond (cond_mask=0.0) instead of asserting.",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "No GPU visible - check --gres=gpu:1"

    out_dir = Path(args.enhanced_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.log_csv) if args.log_csv else out_dir.parent / f"{out_dir.name}_enhance_log.csv"

    with open(args.manifest, newline="", encoding="utf-8") as f:
        all_rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    all_rows.sort(key=lambda r: r["filename"])
    if not all_rows:
        raise SystemExit(f"No rows with split={args.split} in {args.manifest}")

    # Build speaker lookup over FULL split BEFORE any --limit subsampling
    by_spk: Dict[str, List[str]] = defaultdict(list)
    for r in all_rows:
        by_spk[r["speaker_id"]].append(r["filename"])
    all_spks = sorted(by_spk.keys())
    for s in all_spks:
        by_spk[s].sort()

    rows = all_rows
    if args.limit and args.limit < len(rows):
        idx = np.linspace(0, len(rows) - 1, args.limit).round().astype(int)
        rows = [rows[i] for i in sorted(set(idx.tolist()))]
        print(f"[data] limit mode -> {len(rows)} utterances")

    model, info = build_exp07_model(args.ckpt, args.adapter, device)
    cond_mode = info["cond_mode"]
    num_layers = int(info["num_ssl_layers"])
    in_dim = int(info["ssl_in_dim"])

    cache = torch.load(args.wavlm_cache, map_location="cpu") if Path(args.wavlm_cache).is_file() else {"noisy": {}, "clean": {}}
    live_wavlm = None
    fallback_dir = Path(args.test_dir) if args.test_dir else None

    print(
        f"[exp07-eval] cond_mode={cond_mode} eval_mode={args.eval_mode} | "
        f"trainable={info['total_trainable_params']:,} ({info['total_trainable_pct']:.3f}%) | n={len(rows)}"
    )

    log_rows = []
    t_all = time.time()
    for i, r in enumerate(rows, 1):
        fn = r["filename"]
        spk = r["speaker_id"]
        noisy_p = Path(r["noisy_path"])
        if not noisy_p.is_file() and fallback_dir is not None:
            noisy_p = fallback_dir / fn
        if not noisy_p.is_file():
            raise SystemExit(f"Missing noisy audio: {noisy_p}")

        y, sr = torchaudio.load(str(noisy_p))
        assert sr == SR
        if y.size(0) > 1:
            y = y.mean(0, keepdim=True)
        y = y.float()

        ref_fn = ""
        ref_spk = ""
        if args.eval_mode == "zero_cond":
            ssl_stats = torch.zeros((num_layers, in_dim), dtype=torch.float32)
            mask_val = 0.0
            ref_fn = "ZERO"
            ref_spk = "ZERO"
        elif cond_mode == "blind":
            if args.eval_mode == "wrong_speaker":
                si = all_spks.index(spk)
                w_spk = all_spks[(si + 1) % len(all_spks)]
                ref_fn = by_spk[w_spk][0]
                ref_spk = w_spk
                ssl_stats = cache["noisy"][ref_fn].float()
            else:
                ref_fn = fn
                ref_spk = spk
                if fn in cache["noisy"]:
                    ssl_stats = cache["noisy"][fn].float()
                else:
                    if live_wavlm is None:
                        live_wavlm = load_wavlm_base(args.ssl_cache_dir, device)
                    ssl_stats = extract_wavlm_layers_pooled(live_wavlm, y.to(device), num_layers=num_layers).squeeze(0).cpu()
            mask_val = 1.0
        else:
            # Clinical enrollment mode: strictly clean speech from different sentence (matched) or different speaker (wrong_speaker)
            if args.eval_mode == "wrong_speaker":
                si = all_spks.index(spk)
                w_spk = all_spks[(si + 1) % len(all_spks)]
                k = by_spk[spk].index(fn)
                ref_fn = by_spk[w_spk][k % len(by_spk[w_spk])]
                ref_spk = w_spk
                assert ref_spk != spk
                ssl_stats = cache["clean"][ref_fn].float()
                mask_val = 1.0
            else:
                spk_list = by_spk[spk]
                if len(spk_list) < 2:
                    if not args.allow_single_utt_fallback:
                        assert len(spk_list) >= 2, f"Speaker {spk} has <2 utterances in {args.split}"
                    print(f"[warn] Speaker {spk} has only {len(spk_list)} utterance in {args.split} ({fn}) -> falling back to cond_mask=0.0")
                    ssl_stats = torch.zeros((num_layers, in_dim), dtype=torch.float32)
                    mask_val = 0.0
                    ref_fn = "SINGLE_UTT_FALLBACK"
                    ref_spk = spk
                else:
                    k = spk_list.index(fn)
                    ref_fn = spk_list[(k + 1) % len(spk_list)]
                    ref_spk = spk
                    assert ref_fn != fn, "Enrollment reference must be a DIFFERENT sentence!"
                    ssl_stats = cache["clean"][ref_fn].float()
                    mask_val = 1.0

        cond_mask = torch.tensor([[mask_val]], dtype=torch.float32)
        t0 = time.time()
        x_hat = enhance_one_film(model, y, ssl_stats, cond_mask, device)
        dt = time.time() - t0

        assert torch.isfinite(x_hat).all(), f"{fn}: non-finite output"
        if x_hat.size(1) != y.size(1):
            pad = y.size(1) - x_hat.size(1)
            x_hat = torch.nn.functional.pad(x_hat, (0, pad)) if pad > 0 else x_hat[:, : y.size(1)]

        peak = float(x_hat.abs().max())
        clipped = int((x_hat.abs() > 1.0).sum())
        torchaudio.save(str(out_dir / fn), x_hat.clamp(-1.0, 1.0), SR)

        log_rows.append(
            {
                "filename": fn,
                "speaker_id": spk,
                "noise_type": r["noise_type"],
                "snr_db": r["snr_db"],
                "eval_mode": args.eval_mode,
                "ref_filename": ref_fn,
                "ref_speaker_id": ref_spk,
                "cond_mask": f"{mask_val:.1f}",
                "peak": f"{peak:.4f}",
                "clipped": clipped,
                "seconds": f"{dt:.3f}",
            }
        )
        if i % 50 == 0 or i == len(rows):
            print(f"[{i:4d}/{len(rows)}] {fn}  ref={ref_spk} ({ref_fn[:18]})  peak={peak:.2f}")

    write_csv(log_csv, log_rows)
    print(f"[done] {len(log_rows)} files -> {out_dir} ({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()
