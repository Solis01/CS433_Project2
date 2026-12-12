"""
Stage 1 Training Script: Static 1,234-pair PVQD-CHiME Fine-tuning of MP-SENet.

Strictly controlled architecture comparison against EXP02 Full FT (NCSN++M, 13.00 dB / PESQ 1.7178):
  - Training data: exact static 1,234 (clean, noisy) pairs from `pvqd_manifest.csv` (`split == "tr"`).
  - Validation data: exact 265 speaker-disjoint utterances from `pvqd_manifest.csv` (`split == "cv"`).
  - Never touches `tt` split!
  - Configurable composite loss:
      * S1-A (--use_metricgan 0): L_mag + L_pha + L_com + L_stft + L_time + w_sisdr * L_sisdr
      * S1-B (--use_metricgan 1): S1-A + MetricGAN PESQ discriminator (with discriminator warmup)
"""

import argparse
import copy
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from pesq import pesq
from pystoi import stoi
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import SR, mag_pha_istft, mag_pha_stft
from src.datasets import StaticManifestDataset, assert_speaker_disjoint
from src.losses import (
    CompositeSELoss,
    MetricDiscriminator,
    compute_batch_pesq_normalized,
)
from src.model_wrapper import (
    AttrDict,
    MPNet,
    count_parameters,
    enhance_waveform,
    load_mpsenet,
)
from src.paths import DATASET_MANIFESTS, OFFICIAL_CONFIG_PATH


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: MPNet, model: MPNet, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def _eval_one_cv_metrics(clean_np: np.ndarray, est_np: np.ndarray):
    n = min(len(clean_np), len(est_np))
    c = clean_np[:n].astype(np.float64)
    e = est_np[:n].astype(np.float64)

    # Exact SI-SDR definition from storm/scripts/eval_metrics_general.py
    alpha = np.dot(e, c) / (np.dot(c, c) + 1e-12)
    target = alpha * c
    noise = e - target
    si_sdr_val = float(
        10.0 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12))
    )
    try:
        pesq_val = float(pesq(SR, c, e, "wb"))
    except Exception:
        pesq_val = float("nan")
    try:
        estoi_val = float(stoi(c, e, SR, extended=True))
    except Exception:
        estoi_val = float("nan")
    return si_sdr_val, pesq_val, estoi_val


@torch.no_grad()
def evaluate_cv(
    model: MPNet,
    val_ds: StaticManifestDataset,
    h: AttrDict,
    device: torch.device,
    n_jobs: int = 4,
) -> Dict[str, float]:
    model.eval()
    pairs = []
    t0 = time.time()
    for i in range(len(val_ds)):
        item = val_ds[i]
        est = enhance_waveform(model, item["noisy"], h, device=device)
        clean_np = item["clean"].numpy()
        est_np = est.numpy()
        pairs.append((clean_np, est_np))

    jobs = max(1, min(int(n_jobs), len(pairs), 4))
    if jobs == 1:
        res = [_eval_one_cv_metrics(c, e) for c, e in pairs]
    else:
        res = Parallel(n_jobs=jobs)(delayed(_eval_one_cv_metrics)(c, e) for c, e in pairs)

    sdrs = np.array([r[0] for r in res], dtype=np.float64)
    pesqs = np.array([r[1] for r in res], dtype=np.float64)
    estois = np.array([r[2] for r in res], dtype=np.float64)

    mean_sdr = float(np.nanmean(sdrs))
    mean_pesq = float(np.nanmean(pesqs))
    mean_estoi = float(np.nanmean(estois))
    # Composite selection criterion balancing SI-SDR (dB) and PESQ-WB (0.2 PESQ == 1 dB SI-SDR)
    combo = mean_sdr + 5.0 * mean_pesq
    return {
        "cv_n": len(pairs),
        "cv_si_sdr": mean_sdr,
        "cv_pesq": mean_pesq,
        "cv_estoi": mean_estoi,
        "cv_combo": combo,
        "cv_sec": time.time() - t0,
    }


def save_ckpt(
    path: Path,
    model: MPNet,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    args_dict: Dict,
    discriminator: Optional[MetricDiscriminator] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "args": args_dict,
    }
    if discriminator is not None:
        payload["discriminator"] = discriminator.state_dict()
    torch.save(payload, str(path))


def train_one_step(
    generator: MPNet,
    discriminator: Optional[MetricDiscriminator],
    optim_g: torch.optim.Optimizer,
    optim_d: Optional[torch.optim.Optimizer],
    criterion: CompositeSELoss,
    batch: Dict,
    h: AttrDict,
    device: torch.device,
    use_metricgan: bool,
    w_metric_active: float,
    grad_clip: float,
    pesq_jobs: int,
    grad_accum: int = 1,
    do_step: bool = True,
    zero_grad_first: bool = True,
    use_bf16: bool = False,
) -> Dict[str, float]:
    clean_audio = batch["clean"].to(device, non_blocking=True)
    noisy_audio = batch["noisy"].to(device, non_blocking=True)
    valid_lens = batch["valid_len"]

    # Keep STFT/iSTFT and loss computations strictly in FP32; run MPNet backbone in BF16 on CUDA
    clean_mag, clean_pha, clean_com = mag_pha_stft(
        clean_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor
    )
    noisy_mag, noisy_pha, _ = mag_pha_stft(
        noisy_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor
    )

    amp_enabled = bool(use_bf16) and (device.type in ("cuda", "cpu"))
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
    ):
        mag_g, pha_g, com_g = generator(noisy_mag, noisy_pha)

    mag_g = mag_g.float()
    pha_g = pha_g.float()
    com_g = com_g.float()
    audio_g = mag_pha_istft(
        mag_g,
        pha_g,
        h.n_fft,
        h.hop_size,
        h.win_size,
        h.compress_factor,
        length=clean_audio.size(1),
    )
    mag_g_hat, _, com_g_hat = mag_pha_stft(
        audio_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor
    )

    loss_disc_val = 0.0
    loss_metric_val = 0.0
    inv_accum = 1.0 / float(max(1, grad_accum))

    # Optional MetricGAN Discriminator step
    if use_metricgan and discriminator is not None and optim_d is not None:
        one_labels = torch.ones(clean_audio.size(0), device=device)
        batch_pesq_norm = compute_batch_pesq_normalized(
            clean_audio, audio_g.detach(), valid_lens=valid_lens, n_jobs=pesq_jobs
        )
        if zero_grad_first:
            optim_d.zero_grad(set_to_none=True)
        metric_r = discriminator(clean_mag, clean_mag).flatten()
        metric_g_det = discriminator(clean_mag, mag_g_hat.detach()).flatten()
        loss_disc_r = F.mse_loss(metric_r, one_labels)
        if batch_pesq_norm is not None:
            loss_disc_g = F.mse_loss(metric_g_det, batch_pesq_norm.to(device))
        else:
            loss_disc_g = torch.zeros((), device=device)
        loss_disc = loss_disc_r + loss_disc_g
        (loss_disc * inv_accum).backward()
        if do_step:
            max_norm = grad_clip if grad_clip > 0 else float("inf")
            d_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm)
            if torch.isfinite(d_norm):
                optim_d.step()
            else:
                optim_d.zero_grad(set_to_none=True)
                print(f"[warn] Skipped discriminator step: non-finite grad_norm={d_norm}")
        loss_disc_val = float(loss_disc.item())

    # Generator step
    if zero_grad_first:
        optim_g.zero_grad(set_to_none=True)
    loss_gen, stats = criterion(
        clean_audio=clean_audio,
        est_audio=audio_g,
        clean_mag=clean_mag,
        clean_pha=clean_pha,
        clean_com=clean_com,
        est_mag=mag_g,
        est_pha=pha_g,
        est_com=com_g,
        est_com_hat=com_g_hat,
        valid_lens=valid_lens,
    )

    if use_metricgan and discriminator is not None and w_metric_active > 0.0:
        one_labels = torch.ones(clean_audio.size(0), device=device)
        # Freeze discriminator param grads during generator step
        for p in discriminator.parameters():
            p.requires_grad_(False)
        metric_g = discriminator(clean_mag, mag_g_hat).flatten()
        loss_metric = F.mse_loss(metric_g, one_labels)
        for p in discriminator.parameters():
            p.requires_grad_(True)
        loss_gen = loss_gen + w_metric_active * loss_metric
        loss_metric_val = float(loss_metric.item())

    if not torch.isfinite(loss_gen):
        raise RuntimeError(f"Non-finite generator loss detected: {stats}")

    (loss_gen * inv_accum).backward()
    if do_step:
        max_norm = grad_clip if grad_clip > 0 else float("inf")
        g_norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm)
        if torch.isfinite(g_norm):
            optim_g.step()
        else:
            optim_g.zero_grad(set_to_none=True)
            print(f"[warn] Skipped generator step: non-finite grad_norm={g_norm}")

    stats["loss_gen"] = float(loss_gen.item())
    stats["loss_disc"] = loss_disc_val
    stats["loss_metric"] = loss_metric_val
    return stats


def main():
    ap = argparse.ArgumentParser(description="Stage 1 Static PVQD MP-SENet Fine-tuning")
    ap.add_argument("--init_ckpt", default="dns", help="Pretrained ckpt path or 'dns'/'vb'")
    ap.add_argument("--manifest", default=str(DATASET_MANIFESTS["pvqd"]))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=25)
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

    # Loss weights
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
    ap.add_argument("--patience", type=int, default=10, help="Early stop after N evals without combo gain")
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

    # Datasets (strictly tr & cv only, speaker-disjoint check)
    tr_max = args.batch_size * max(2, args.grad_accum * 2) if args.smoke else 0
    cv_max = 10 if args.smoke else 0
    train_ds = StaticManifestDataset(
        args.manifest,
        split="tr",
        segment_size=args.segment_size,
        is_train=True,
        max_files=tr_max,
        preload=bool(args.preload),
    )
    val_ds = StaticManifestDataset(
        args.manifest,
        split="cv",
        segment_size=args.segment_size,
        is_train=False,
        max_files=cv_max,
        preload=bool(args.preload),
    )
    assert_speaker_disjoint(train_ds.rows, val_ds.rows, "tr", "cv")
    print(
        f"[data] Static PVQD tr={len(train_ds)} ({len(train_ds.speakers)} spks) | "
        f"cv={len(val_ds)} ({len(val_ds.speakers)} spks) | preload={args.preload} | smoke={args.smoke}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.preload else args.num_workers,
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

    # Epoch 0 zero-shot baseline on PVQD cv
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

    # Save initial weights as fallback so checkpoints always exist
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

        # Discriminator warmup: train D first before sending adversarial gradients to G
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
        cur_lr = float(optim_g.param_groups[0]["lr"])
        ep_sec = time.time() - t_ep
        vram_str = (
            f" | peak_vram={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GiB"
            if device.type == "cuda"
            else ""
        )

        print(
            f"[epoch {epoch:03d}/{epochs:03d}] lr={cur_lr:.2e} | "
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
            # Rewrite history.csv after every eval
            fieldnames = list(dict.fromkeys(k for r in history_rows for k in r.keys()))
            with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(history_rows)

            save_ckpt(out_dir / "last.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)

            if (not args.smoke) and no_improve_evals >= args.patience:
                print(f"[early-stop] No cv_combo improvement for {args.patience} evals. Stopping at epoch {epoch}.")
                break

    print(
        f"[done] Training complete -> {out_dir}\n"
        f"  best cv_si_sdr={best_sisdr:.3f} dB | best cv_pesq={best_pesq:.4f} | best cv_combo={best_combo:.3f}"
    )


if __name__ == "__main__":
    main()
