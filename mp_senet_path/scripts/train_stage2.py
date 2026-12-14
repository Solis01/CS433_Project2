"""
Stage 2 Training Script: Online Dynamic CHiME-3 Noise Augmentation + Linear SpecMix
(strictly following arXiv:2602.14671 with ZERO external pathological data and ZERO leakage).

Controlled variable relative to Stage 1:
  - Same model architecture (MPNet, 2.263M), same `g_best_dns` init, same loss & EMA recipe.
  - Same 1,234 clean pathological `PVQD tr` utterances, now dynamically remixed on-the-fly
    with ONLY the 9 `tr`-exclusive CHiME-3 CH5 background sessions (`SNR ~ Uniform[-6, 14] dB`)
    plus batch-level linear complex-STFT SpecMix (`p_specmix`).
  - Validation (`PVQD cv`, n=265) and Test (`PVQD tt`, n=264) remain 100% static and untouched!
"""

import argparse
import copy
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage1 import (
    evaluate_cv,
    save_ckpt,
    seed_everything,
    train_one_step,
    update_ema,
)
from src.datasets import StaticManifestDataset, assert_speaker_disjoint
from src.dynamic_aug import DynamicPVQDDataset, apply_batch_specmix
from src.losses import CompositeSELoss, MetricDiscriminator
from src.model_wrapper import MPNet, count_parameters, load_mpsenet
from src.paths import DATASET_MANIFESTS, OFFICIAL_CONFIG_PATH


def main():
    ap = argparse.ArgumentParser(description="Stage 2 Dynamic CHiME-3 + SpecMix MP-SENet Fine-tuning")
    ap.add_argument("--init_ckpt", default="dns", help="Pretrained ckpt path or 'dns'/'vb'")
    ap.add_argument("--manifest", default=str(DATASET_MANIFESTS["pvqd"]))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--grad_checkpoint", type=int, default=0, choices=(0, 1))
    ap.add_argument("--bf16", type=int, default=1, choices=(0, 1))
    ap.add_argument("--segment_size", type=int, default=32000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--ema_decay", type=float, default=0.995)

    # Dynamic mixing & SpecMix controls
    ap.add_argument("--snr_min", type=float, default=-6.0)
    ap.add_argument("--snr_max", type=float, default=14.0)
    ap.add_argument("--p_static", type=float, default=0.15, help="Prob of keeping original static pair")
    ap.add_argument("--p_specmix", type=float, default=0.5, help="Prob of linear TF SpecMix")
    ap.add_argument("--specmix_freq_ratio", type=float, default=0.25)
    ap.add_argument("--specmix_time_ratio", type=float, default=0.25)

    # Loss weights (matched to Stage 1)
    ap.add_argument("--w_mag", type=float, default=0.9)
    ap.add_argument("--w_pha", type=float, default=0.3)
    ap.add_argument("--w_com", type=float, default=0.1)
    ap.add_argument("--w_stft", type=float, default=0.1)
    ap.add_argument("--w_time", type=float, default=0.2)
    ap.add_argument("--w_sisdr", type=float, default=0.05)

    # MetricGAN switch
    ap.add_argument("--use_metricgan", type=int, default=0, choices=(0, 1))
    ap.add_argument("--w_metric", type=float, default=0.05)
    ap.add_argument("--disc_lr", type=float, default=1e-4)
    ap.add_argument("--disc_warmup_epochs", type=int, default=2)
    ap.add_argument("--pesq_jobs", type=int, default=4)

    # Eval / system
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--preload", type=int, default=1, choices=(0, 1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0, choices=(0, 1))
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args()

    seed_everything(args.seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested cuda but no GPU available")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OFFICIAL_CONFIG_PATH, out_dir / "config.json")
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    # Dynamic train dataset (strictly tr clean + tr-only 9 CHiME-3 sessions) & static cv
    tr_max = args.batch_size * max(2, args.grad_accum * 2) if args.smoke else 0
    cv_max = 10 if args.smoke else 0

    t_load = time.time()
    train_ds = DynamicPVQDDataset(
        manifest_path=args.manifest,
        split="tr",
        segment_size=args.segment_size,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        p_static=args.p_static,
        max_files=tr_max,
        preload_speech=bool(args.preload),
        preload_noise=bool(args.preload) and (not args.smoke),
    )
    val_ds = StaticManifestDataset(
        manifest_path=args.manifest,
        split="cv",
        segment_size=args.segment_size,
        is_train=False,
        max_files=cv_max,
        preload=bool(args.preload),
    )
    assert_speaker_disjoint(train_ds.rows, val_ds.rows, "tr", "cv")
    print(
        f"[data] Dynamic PVQD tr={len(train_ds)} ({len(train_ds.speakers)} spks, "
        f"{len(train_ds.noise_filenames)} tr-only CHiME-3 noise sessions) | "
        f"static cv={len(val_ds)} ({len(val_ds.speakers)} spks) | "
        f"p_static={args.p_static} | p_specmix={args.p_specmix} | "
        f"SNR=[{args.snr_min}, {args.snr_max}] | load={time.time()-t_load:.1f}s"
    )
    print(f"[data] tr noise sessions: {train_ds.noise_filenames}")

    # When preloaded in RAM, num_workers=0 avoids copying 1 GB noise cache across workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if (args.preload and not args.smoke) else 0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    generator, h, _ = load_mpsenet(args.init_ckpt, device=device, strict=True)
    if args.segment_size % int(h.hop_size) != 0:
        raise ValueError(
            f"segment_size ({args.segment_size}) must be a multiple of hop_size ({h.hop_size})"
        )
    generator.set_grad_checkpointing(bool(args.grad_checkpoint))
    total_p, train_p = count_parameters(generator)
    print(
        f"[model] Init from '{args.init_ckpt}' | MPNet params={total_p/1e6:.3f}M "
        f"(trainable={train_p/1e6:.3f}M) | bs={args.batch_size}x{args.grad_accum} "
        f"| grad_ckpt={args.grad_checkpoint} | bf16={args.bf16} "
        f"| use_metricgan={args.use_metricgan} | w_sisdr={args.w_sisdr}"
    )

    ema_model: Optional[MPNet] = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(generator).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    discriminator: Optional[MetricDiscriminator] = None
    optim_d: Optional[torch.optim.Optimizer] = None
    if args.use_metricgan:
        discriminator = MetricDiscriminator().to(device)
        optim_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=args.disc_lr,
            betas=(0.8, 0.99),
            weight_decay=args.weight_decay,
        )

    optim_g = torch.optim.AdamW(
        generator.parameters(),
        lr=args.lr,
        betas=(0.8, 0.99),
        weight_decay=args.weight_decay,
    )

    epochs = 1 if args.smoke else args.epochs
    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = 0 if args.smoke else args.warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler_g = torch.optim.lr_scheduler.LambdaLR(optim_g, lr_lambda=lr_lambda)
    scheduler_d = (
        torch.optim.lr_scheduler.LambdaLR(optim_d, lr_lambda=lr_lambda)
        if optim_d is not None
        else None
    )

    criterion = CompositeSELoss(
        w_mag=args.w_mag,
        w_pha=args.w_pha,
        w_com=args.w_com,
        w_stft=args.w_stft,
        w_time=args.w_time,
        w_sisdr=args.w_sisdr,
    )

    # Epoch 0 baseline on static PVQD cv
    eval_model = ema_model if ema_model is not None else generator
    ep0 = evaluate_cv(eval_model, val_ds, h, device=device, n_jobs=args.pesq_jobs)
    print(
        f"[epoch 000 | init] cv_si_sdr={ep0['cv_si_sdr']:.3f} dB | "
        f"cv_pesq={ep0['cv_pesq']:.4f} | cv_estoi={ep0['cv_estoi']:.4f} | "
        f"cv_combo={ep0['cv_combo']:.3f} ({ep0['cv_sec']:.1f}s)"
    )

    best_sisdr = ep0["cv_si_sdr"]
    best_pesq = ep0["cv_pesq"]
    best_combo = ep0["cv_combo"]
    no_improve_evals = 0
    global_step = 0
    history_rows: List[Dict] = [{"epoch": 0, "step": 0, "lr": args.lr, **ep0}]

    for ckpt_name in ("best_sisdr.pt", "best_pesq.pt", "best_combo.pt"):
        save_ckpt(out_dir / ckpt_name, eval_model, 0, 0, ep0, vars(args), discriminator)

    for epoch in range(1, epochs + 1):
        generator.train()
        if discriminator is not None:
            discriminator.train()

        t_ep = time.time()
        acc: Dict[str, List[float]] = {
            "loss_gen": [],
            "loss_mag": [],
            "loss_pha": [],
            "loss_com": [],
            "loss_stft": [],
            "loss_time": [],
            "loss_sisdr": [],
            "batch_sisdr_db": [],
            "loss_disc": [],
            "loss_metric": [],
        }
        dyn_fracs: List[float] = []

        if args.use_metricgan:
            if args.smoke or epoch > args.disc_warmup_epochs:
                w_metric_active = args.w_metric
            else:
                w_metric_active = 0.0
        else:
            w_metric_active = 0.0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        max_micro = 2 * grad_accum if args.smoke else len(train_loader)
        for step_idx, batch in enumerate(train_loader, 1):
            if args.smoke and step_idx > max_micro:
                break

            dyn_fracs.append(float(batch["is_dynamic"].float().mean().item()))

            # Apply linear complex-STFT SpecMix on GPU/CPU before forward pass
            if args.p_specmix > 0.0:
                clean_b = batch["clean"].to(device, non_blocking=True)
                noisy_b = batch["noisy"].to(device, non_blocking=True)
                vl_b = batch["valid_len"]
                clean_b, noisy_b, vl_b = apply_batch_specmix(
                    clean_b,
                    noisy_b,
                    vl_b,
                    p_specmix=args.p_specmix,
                    max_freq_ratio=args.specmix_freq_ratio,
                    max_time_ratio=args.specmix_time_ratio,
                    n_fft=int(h.n_fft),
                    hop_size=int(h.hop_size),
                    win_size=int(h.win_size),
                )
                batch = {
                    "clean": clean_b,
                    "noisy": noisy_b,
                    "valid_len": vl_b,
                }

            zero_first = ((step_idx - 1) % grad_accum) == 0
            is_last_batch = (step_idx == max_micro) or (step_idx == len(train_loader))
            do_step = (step_idx % grad_accum == 0) or is_last_batch
            stats = train_one_step(
                generator=generator,
                discriminator=discriminator,
                optim_g=optim_g,
                optim_d=optim_d,
                criterion=criterion,
                batch=batch,
                h=h,
                device=device,
                use_metricgan=bool(args.use_metricgan),
                w_metric_active=w_metric_active,
                grad_clip=args.grad_clip,
                pesq_jobs=args.pesq_jobs,
                grad_accum=grad_accum,
                do_step=do_step,
                zero_grad_first=zero_first,
                use_bf16=bool(args.bf16) and (device.type == "cuda"),
            )
            if do_step:
                scheduler_g.step()
                if scheduler_d is not None:
                    scheduler_d.step()
                if ema_model is not None:
                    eff_decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    update_ema(ema_model, generator, eff_decay)
                global_step += 1

            for k in acc:
                acc[k].append(stats[k])

        tr_summary = {k: float(np.mean(v)) for k, v in acc.items() if v}
        dyn_pct = 100.0 * float(np.mean(dyn_fracs)) if dyn_fracs else 0.0
        cur_lr = float(optim_g.param_groups[0]["lr"])
        ep_sec = time.time() - t_ep
        vram_str = (
            f" | peak_vram={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GiB"
            if device.type == "cuda"
            else ""
        )

        print(
            f"[epoch {epoch:03d}/{epochs:03d}] lr={cur_lr:.2e} | dyn={dyn_pct:.0f}% | "
            f"loss_g={tr_summary['loss_gen']:.4f} (mag={tr_summary['loss_mag']:.4f}, "
            f"pha={tr_summary['loss_pha']:.4f}, time={tr_summary['loss_time']:.4f}, "
            f"sdr={tr_summary['batch_sisdr_db']:.2f}dB, disc={tr_summary['loss_disc']:.4f}, "
            f"met={tr_summary['loss_metric']:.4f}) | {ep_sec:.1f}s{vram_str}"
        )

        should_eval = args.smoke or (epoch % args.eval_every == 0) or (epoch == epochs)
        if should_eval:
            eval_model = ema_model if ema_model is not None else generator
            val_m = evaluate_cv(eval_model, val_ds, h, device=device, n_jobs=args.pesq_jobs)
            improved = []
            if val_m["cv_si_sdr"] > best_sisdr or args.smoke:
                best_sisdr = val_m["cv_si_sdr"]
                save_ckpt(out_dir / "best_sisdr.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("SI-SDR*")
            if val_m["cv_pesq"] > best_pesq or args.smoke:
                best_pesq = val_m["cv_pesq"]
                save_ckpt(out_dir / "best_pesq.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("PESQ*")
            if val_m["cv_combo"] > best_combo or args.smoke:
                best_combo = val_m["cv_combo"]
                no_improve_evals = 0
                save_ckpt(out_dir / "best_combo.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("COMBO*")
            else:
                no_improve_evals += 1

            flag = " ".join(improved) if improved else f"patience={no_improve_evals}/{args.patience}"
            print(
                f"  [val ep {epoch:03d}] cv_si_sdr={val_m['cv_si_sdr']:.3f} dB | "
                f"cv_pesq={val_m['cv_pesq']:.4f} | cv_estoi={val_m['cv_estoi']:.4f} | "
                f"cv_combo={val_m['cv_combo']:.3f} ({val_m['cv_sec']:.1f}s)  [{flag}]"
            )

            row = {"epoch": epoch, "step": global_step, "lr": cur_lr, **tr_summary, **val_m}
            history_rows.append(row)
            fieldnames = list(dict.fromkeys(k for r in history_rows for k in r.keys()))
            with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(history_rows)

            save_ckpt(out_dir / "last.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)

            if (not args.smoke) and no_improve_evals >= args.patience:
                print(
                    f"[early-stop] No cv_combo improvement for {args.patience} evals. "
                    f"Stopping at epoch {epoch}."
                )
                break

    print(
        f"[done] Stage 2 Training complete -> {out_dir}\n"
        f"  best cv_si_sdr={best_sisdr:.3f} dB | best cv_pesq={best_pesq:.4f} | best cv_combo={best_combo:.3f}"
    )


if __name__ == "__main__":
    main()
