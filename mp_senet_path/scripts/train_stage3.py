"""
Stage 3 Training Script: Voice-Conditioned MP-SENet with Zero-Initialized FiLM.

Supports:
  - Mode 3A (--mode blind)  : Blind Acoustic VoiceProbe (CPP-proxy + clinical subbands + CNN + ASP)
  - Mode 3B (--mode unified): Personalized 2-3s Different-Sentence Enrollment + Blind Fallback
                              (conditioning dropout p_drop_enroll=0.25)

Warm-starts MPNet backbone (and optionally MetricDiscriminator!) from Stage 2's champion
`checkpoints/stage2_s2b_dynonly_mg/best_combo.pt` with zero-initialized FiLM so step 0 is
100% equivalent to Stage 2, then fine-tunes with differential learning rates on pure dynamic
CHiME-3 augmentation (`p_specmix=0.0`, preserving single-speaker harmonic & voice identity).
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
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage1 import _eval_one_cv_metrics, seed_everything
from src.audio_utils import mag_pha_istft, mag_pha_stft, read_wav_16k
from src.datasets import StaticManifestDataset, assert_speaker_disjoint
from src.enroll_dataset import (
    DynamicEnrollmentPVQDDataset,
    build_deterministic_eval_enroll_map,
)
from src.losses import (
    CompositeSELoss,
    MetricDiscriminator,
    compute_batch_pesq_normalized,
)
from src.model_wrapper import AttrDict, count_parameters
from src.paths import DATASET_MANIFESTS, OFFICIAL_CONFIG_PATH, PROJECT_ROOT as PROJ_PATH
from src.voice_probe import (
    VoiceConditionedMPNet,
    build_voice_conditioned_mpnet,
    compute_voice_consistency_losses,
    enhance_waveform_conditioned,
)

DEFAULT_STAGE2_CKPT = (
    PROJ_PATH / "checkpoints" / "stage2_s2b_dynonly_mg" / "best_combo.pt"
)


def _make_frame_mask(
    valid_lens: torch.Tensor, n_frames: int, hop_size: int, device: torch.device
) -> torch.Tensor:
    """Boolean frame mask [B, n_frames] marking frames within each utterance's valid_len."""
    b = valid_lens.size(0)
    idx = torch.arange(n_frames, device=device).unsqueeze(0).expand(b, -1)
    # center=True STFT frame t is centered at t * hop_size
    max_frame = torch.clamp((valid_lens.to(device) // hop_size) + 1, min=1, max=n_frames)
    return idx < max_frame.unsqueeze(1)


@torch.no_grad()
def update_ema_vc(
    ema_model: VoiceConditionedMPNet, model: VoiceConditionedMPNet, decay: float
) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def evaluate_cv_conditioned(
    model: VoiceConditionedMPNet,
    val_ds: StaticManifestDataset,
    h: AttrDict,
    device: torch.device,
    enroll_mode: str = "matched",
    n_jobs: int = 4,
    clean_cache: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    model.eval()
    eff_mode = "blind" if model.mode == "blind" else enroll_mode
    enroll_map = build_deterministic_eval_enroll_map(val_ds.rows, enroll_mode=eff_mode, seed=42)

    pairs = []
    t0 = time.time()
    for i in range(len(val_ds)):
        item = val_ds[i]
        fn = item["filename"]
        enroll_row = enroll_map.get(fn)
        enroll_1d = None
        if enroll_row is not None:
            e_fn = enroll_row["filename"]
            if clean_cache is not None and e_fn in clean_cache:
                e_np = clean_cache[e_fn]
            else:
                e_np = read_wav_16k(enroll_row["clean_path"])
                if clean_cache is not None:
                    clean_cache[e_fn] = e_np
            enroll_1d = torch.from_numpy(e_np)

        est = enhance_waveform_conditioned(
            model, item["noisy"], h, device=device, enroll_1d=enroll_1d
        )
        pairs.append((item["clean"].numpy(), est.numpy()))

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
    return {
        "cv_n": len(pairs),
        "cv_si_sdr": mean_sdr,
        "cv_pesq": mean_pesq,
        "cv_estoi": mean_estoi,
        "cv_combo": mean_sdr + 5.0 * mean_pesq,
        "cv_sec": time.time() - t0,
    }


def save_stage3_ckpt(
    path: Path,
    model: VoiceConditionedMPNet,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    args_dict: Dict,
    discriminator: Optional[MetricDiscriminator] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vc_model": model.state_dict(),
        "vc_config": {
            "mode": model.mode,
            "z_dim": model.z_dim,
            "gamma_scale": model.film_gen.gamma_scale,
        },
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "args": args_dict,
    }
    if discriminator is not None:
        payload["discriminator"] = discriminator.state_dict()
    torch.save(payload, str(path))


def train_one_step_stage3(
    model: VoiceConditionedMPNet,
    discriminator: Optional[MetricDiscriminator],
    optim_g: torch.optim.Optimizer,
    optim_d: Optional[torch.optim.Optimizer],
    criterion: CompositeSELoss,
    batch: Dict,
    h: AttrDict,
    device: torch.device,
    use_metricgan: bool,
    w_metric_active: float,
    w_distill: float,
    w_spk: float,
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

    clean_mag, clean_pha, clean_com = mag_pha_stft(
        clean_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor
    )
    noisy_mag, noisy_pha, _ = mag_pha_stft(
        noisy_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor
    )
    noisy_fmask = _make_frame_mask(valid_lens, noisy_mag.size(2), int(h.hop_size), device)

    enroll_mag = None
    enroll_fmask = None
    has_enroll = None
    if model.mode == "unified":
        enroll_audio = batch["enroll"].to(device, non_blocking=True)
        enroll_vl = batch["enroll_valid_len"]
        has_enroll = batch["has_enroll"].to(device=device, dtype=torch.float32)
        enroll_mag, _, _ = mag_pha_stft(
            enroll_audio, h.n_fft, h.hop_size, h.win_size, h.compress_factor
        )
        enroll_fmask = _make_frame_mask(enroll_vl, enroll_mag.size(2), int(h.hop_size), device)

    amp_enabled = bool(use_bf16) and (device.type in ("cuda", "cpu"))
    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
    ):
        mag_g, pha_g, com_g, aux = model(
            noisy_mag,
            noisy_pha,
            enroll_amp=enroll_mag,
            has_enroll=has_enroll,
            noisy_frame_mask=noisy_fmask,
            enroll_frame_mask=enroll_fmask,
            return_aux=True,
        )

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

    # Optional MetricGAN discriminator step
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

    # Generator + VoiceProbe + FiLM step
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
        for p in discriminator.parameters():
            p.requires_grad_(False)
        metric_g = discriminator(clean_mag, mag_g_hat).flatten()
        loss_metric = F.mse_loss(metric_g, one_labels)
        for p in discriminator.parameters():
            p.requires_grad_(True)
        loss_gen = loss_gen + w_metric_active * loss_metric
        loss_metric_val = float(loss_metric.item())

    # Self-supervised voice representation regularization
    loss_distill_val = 0.0
    loss_spk_val = 0.0
    if w_distill > 0.0 or w_spk > 0.0:
        l_distill, l_spk = compute_voice_consistency_losses(
            model=model,
            clean_mag=clean_mag,
            z_blind=aux["z_blind"],
            z_enroll=aux["z_enroll"],
            has_enroll=has_enroll,
            clean_frame_mask=noisy_fmask,
        )
        loss_gen = loss_gen + w_distill * l_distill + w_spk * l_spk
        loss_distill_val = float(l_distill.item())
        loss_spk_val = float(l_spk.item())

    if not torch.isfinite(loss_gen):
        raise RuntimeError(f"Non-finite Stage 3 generator loss: {stats}")

    (loss_gen * inv_accum).backward()
    if do_step:
        max_norm = grad_clip if grad_clip > 0 else float("inf")
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        g_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
        if torch.isfinite(g_norm):
            optim_g.step()
        else:
            optim_g.zero_grad(set_to_none=True)
            print(f"[warn] Skipped Stage 3 generator step: non-finite grad_norm={g_norm}")

    # Track FiLM modulation magnitude (verifies FiLM actively learns away from 0)
    gamma_abs = float(
        np.mean([g.detach().abs().mean().item() for g, _ in aux["film_params"].values()])
    )
    stats["loss_gen"] = float(loss_gen.item())
    stats["loss_disc"] = loss_disc_val
    stats["loss_metric"] = loss_metric_val
    stats["loss_distill"] = loss_distill_val
    stats["loss_spk"] = loss_spk_val
    stats["film_gamma_abs"] = gamma_abs
    return stats


def main():
    ap = argparse.ArgumentParser(description="Stage 3 Voice-Conditioned MP-SENet (FiLM) Training")
    ap.add_argument("--init_ckpt", default=str(DEFAULT_STAGE2_CKPT))
    ap.add_argument("--init_disc_from_ckpt", type=int, default=1, choices=(0, 1))
    ap.add_argument("--manifest", default=str(DATASET_MANIFESTS["pvqd"]))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", default="unified", choices=("blind", "unified"))
    ap.add_argument("--z_dim", type=int, default=128)
    ap.add_argument("--gamma_scale", type=float, default=0.5)

    # Optimization & schedule
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--freeze_backbone_epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--grad_checkpoint", type=int, default=0, choices=(0, 1))
    ap.add_argument("--bf16", type=int, default=1, choices=(0, 1))
    ap.add_argument("--segment_size", type=int, default=32000)
    ap.add_argument("--enroll_size", type=int, default=32000)
    ap.add_argument("--backbone_lr", type=float, default=3e-5)
    ap.add_argument("--cond_lr", type=float, default=3e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--ema_decay", type=float, default=0.995)

    # Dynamic mixing & enrollment dropout
    ap.add_argument("--snr_min", type=float, default=-6.0)
    ap.add_argument("--snr_max", type=float, default=14.0)
    ap.add_argument("--p_static", type=float, default=0.15)
    ap.add_argument("--p_drop_enroll", type=float, default=0.25)

    # Loss weights
    ap.add_argument("--w_mag", type=float, default=0.9)
    ap.add_argument("--w_pha", type=float, default=0.3)
    ap.add_argument("--w_com", type=float, default=0.1)
    ap.add_argument("--w_stft", type=float, default=0.1)
    ap.add_argument("--w_time", type=float, default=0.2)
    ap.add_argument("--w_sisdr", type=float, default=0.05)
    ap.add_argument("--w_distill", type=float, default=0.05)
    ap.add_argument("--w_spk", type=float, default=0.02)

    # MetricGAN
    ap.add_argument("--use_metricgan", type=int, default=1, choices=(0, 1))
    ap.add_argument("--w_metric", type=float, default=0.05)
    ap.add_argument("--disc_lr", type=float, default=5e-5)
    ap.add_argument("--disc_warmup_epochs", type=int, default=0)
    ap.add_argument("--pesq_jobs", type=int, default=4)

    # System
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=6)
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

    # Datasets (tr dynamic + enrollment; cv static)
    tr_max = args.batch_size * max(2, args.grad_accum * 2) if args.smoke else 0
    cv_max = 10 if args.smoke else 0

    t_load = time.time()
    train_ds = DynamicEnrollmentPVQDDataset(
        manifest_path=args.manifest,
        split="tr",
        segment_size=args.segment_size,
        enroll_size=args.enroll_size,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        p_static=args.p_static,
        p_drop_enroll=args.p_drop_enroll,
        use_enrollment=(args.mode == "unified"),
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
        f"[data] Stage 3 ({args.mode}) tr={len(train_ds)} ({len(train_ds.speakers)} spks, "
        f"{train_ds.n_utts_with_enroll}/{len(train_ds)} with diff-sentence enroll, "
        f"9 tr-only CHiME-3 sessions) | cv={len(val_ds)} ({len(val_ds.speakers)} spks) | "
        f"load={time.time()-t_load:.1f}s"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # Build VoiceConditionedMPNet warm-started from Stage 2
    model, h = build_voice_conditioned_mpnet(
        init_ckpt=args.init_ckpt,
        mode=args.mode,
        z_dim=args.z_dim,
        gamma_scale=args.gamma_scale,
        device=device,
    )
    model.set_grad_checkpointing(bool(args.grad_checkpoint))
    tot_p, _ = count_parameters(model)
    bb_p, _ = count_parameters(model.backbone)
    cond_p = tot_p - bb_p
    print(
        f"[model] VoiceConditionedMPNet ({args.mode}) | init='{args.init_ckpt}' | "
        f"total={tot_p/1e6:.3f}M (backbone={bb_p/1e6:.3f}M, probe+FiLM={cond_p/1e3:.1f}k) | "
        f"bs={args.batch_size}x{args.grad_accum} | bf16={args.bf16}"
    )

    ema_model: Optional[VoiceConditionedMPNet] = None
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    # Optional MetricGAN discriminator (warm-started from Stage 2 checkpoint when available!)
    discriminator: Optional[MetricDiscriminator] = None
    optim_d: Optional[torch.optim.Optimizer] = None
    disc_warm_loaded = False
    if args.use_metricgan:
        discriminator = MetricDiscriminator().to(device)
        if args.init_disc_from_ckpt and Path(args.init_ckpt).is_file():
            raw_ckpt = torch.load(str(args.init_ckpt), map_location=device, weights_only=False)
            if isinstance(raw_ckpt, dict) and "discriminator" in raw_ckpt:
                discriminator.load_state_dict(raw_ckpt["discriminator"], strict=True)
                disc_warm_loaded = True
                print("[disc] Warm-started MetricDiscriminator from Stage 2 checkpoint!")
        optim_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=args.disc_lr,
            betas=(0.8, 0.99),
            weight_decay=args.weight_decay,
        )

    # Differential learning rates: gentle backbone_lr vs 10x faster probe+FiLM cond_lr
    optim_g = torch.optim.AdamW(
        [
            {"params": list(model.backbone_parameters()), "lr": args.backbone_lr},
            {"params": list(model.conditioning_parameters()), "lr": args.cond_lr},
        ],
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
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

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

    cv_clean_cache: Dict[str, np.ndarray] = {}
    eval_model = ema_model if ema_model is not None else model
    primary_eval_mode = "matched" if args.mode == "unified" else "blind"
    ep0 = evaluate_cv_conditioned(
        eval_model,
        val_ds,
        h,
        device=device,
        enroll_mode=primary_eval_mode,
        n_jobs=args.pesq_jobs,
        clean_cache=cv_clean_cache,
    )
    print(
        f"[epoch 000 | init ({primary_eval_mode})] cv_si_sdr={ep0['cv_si_sdr']:.3f} dB | "
        f"cv_pesq={ep0['cv_pesq']:.4f} | cv_estoi={ep0['cv_estoi']:.4f} | "
        f"cv_combo={ep0['cv_combo']:.3f} ({ep0['cv_sec']:.1f}s)"
    )

    best_sisdr = ep0["cv_si_sdr"]
    best_pesq = ep0["cv_pesq"]
    best_combo = ep0["cv_combo"]
    no_improve_evals = 0
    global_step = 0
    history_rows: List[Dict] = [{"epoch": 0, "step": 0, **ep0}]

    for ckpt_name in ("best_sisdr.pt", "best_pesq.pt", "best_combo.pt"):
        save_stage3_ckpt(out_dir / ckpt_name, eval_model, 0, 0, ep0, vars(args), discriminator)

    disc_warmup = 0 if disc_warm_loaded else max(2, args.disc_warmup_epochs)

    for epoch in range(1, epochs + 1):
        # Optional backbone freeze during initial warmup epochs so VoiceProbe/FiLM stabilize first
        freeze_bb = (not args.smoke) and (epoch <= args.freeze_backbone_epochs)
        for p in model.backbone_parameters():
            p.requires_grad_(not freeze_bb)

        model.train()
        if discriminator is not None:
            discriminator.train()

        t_ep = time.time()
        acc: Dict[str, List[float]] = {
            "loss_gen": [],
            "loss_mag": [],
            "loss_pha": [],
            "loss_time": [],
            "batch_sisdr_db": [],
            "loss_disc": [],
            "loss_metric": [],
            "loss_distill": [],
            "loss_spk": [],
            "film_gamma_abs": [],
        }

        if args.use_metricgan:
            w_metric_active = args.w_metric if (args.smoke or epoch > disc_warmup) else 0.0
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

            stats = train_one_step_stage3(
                model=model,
                discriminator=discriminator,
                optim_g=optim_g,
                optim_d=optim_d,
                criterion=criterion,
                batch=batch,
                h=h,
                device=device,
                use_metricgan=bool(args.use_metricgan),
                w_metric_active=w_metric_active,
                w_distill=args.w_distill,
                w_spk=args.w_spk if args.mode == "unified" else 0.0,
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
                    update_ema_vc(ema_model, model, eff_decay)
                global_step += 1

            for k in acc:
                acc[k].append(stats[k])

        tr_s = {k: float(np.mean(v)) for k, v in acc.items() if v}
        lr_bb = float(optim_g.param_groups[0]["lr"])
        lr_cd = float(optim_g.param_groups[1]["lr"])
        ep_sec = time.time() - t_ep
        vram_str = (
            f" | vram={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GiB"
            if device.type == "cuda"
            else ""
        )
        bb_tag = "FROZEN" if freeze_bb else f"{lr_bb:.1e}"
        print(
            f"[epoch {epoch:03d}/{epochs:03d}] lr=(bb:{bb_tag}, cond:{lr_cd:.1e}) | "
            f"loss_g={tr_s['loss_gen']:.4f} (sdr={tr_s['batch_sisdr_db']:.2f}dB, "
            f"disc={tr_s['loss_disc']:.4f}, dist={tr_s['loss_distill']:.3f}, "
            f"spk={tr_s['loss_spk']:.3f}, |g|={tr_s['film_gamma_abs']:.4f}) | {ep_sec:.1f}s{vram_str}"
        )

        should_eval = args.smoke or (epoch % args.eval_every == 0) or (epoch == epochs)
        if should_eval:
            eval_model = ema_model if ema_model is not None else model
            val_m = evaluate_cv_conditioned(
                eval_model,
                val_ds,
                h,
                device=device,
                enroll_mode=primary_eval_mode,
                n_jobs=args.pesq_jobs,
                clean_cache=cv_clean_cache,
            )
            blind_note = ""
            if args.mode == "unified":
                val_b = evaluate_cv_conditioned(
                    eval_model,
                    val_ds,
                    h,
                    device=device,
                    enroll_mode="blind",
                    n_jobs=args.pesq_jobs,
                    clean_cache=cv_clean_cache,
                )
                val_m["cv_blind_si_sdr"] = val_b["cv_si_sdr"]
                val_m["cv_blind_pesq"] = val_b["cv_pesq"]
                blind_note = (
                    f" | blind=({val_b['cv_si_sdr']:.3f}dB, {val_b['cv_pesq']:.4f})"
                )

            improved = []
            if val_m["cv_si_sdr"] > best_sisdr or args.smoke:
                best_sisdr = val_m["cv_si_sdr"]
                save_stage3_ckpt(out_dir / "best_sisdr.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("SI-SDR*")
            if val_m["cv_pesq"] > best_pesq or args.smoke:
                best_pesq = val_m["cv_pesq"]
                save_stage3_ckpt(out_dir / "best_pesq.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("PESQ*")
            if val_m["cv_combo"] > best_combo or args.smoke:
                best_combo = val_m["cv_combo"]
                no_improve_evals = 0
                save_stage3_ckpt(out_dir / "best_combo.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)
                improved.append("COMBO*")
            else:
                no_improve_evals += 1

            flag = " ".join(improved) if improved else f"patience={no_improve_evals}/{args.patience}"
            print(
                f"  [val ep {epoch:03d} ({primary_eval_mode})] cv_si_sdr={val_m['cv_si_sdr']:.3f} dB | "
                f"cv_pesq={val_m['cv_pesq']:.4f} | cv_estoi={val_m['cv_estoi']:.4f} | "
                f"cv_combo={val_m['cv_combo']:.3f}{blind_note} ({val_m['cv_sec']:.1f}s)  [{flag}]"
            )

            row = {"epoch": epoch, "step": global_step, **tr_s, **val_m}
            history_rows.append(row)
            fieldnames = list(dict.fromkeys(k for r in history_rows for k in r.keys()))
            with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(history_rows)

            save_stage3_ckpt(out_dir / "last.pt", eval_model, epoch, global_step, val_m, vars(args), discriminator)

            if (not args.smoke) and no_improve_evals >= args.patience:
                print(f"[early-stop] No cv_combo improvement for {args.patience} evals. Stopping at epoch {epoch}.")
                break

    print(
        f"[done] Stage 3 ({args.mode}) complete -> {out_dir}\n"
        f"  best cv_si_sdr={best_sisdr:.3f} dB | best cv_pesq={best_pesq:.4f} | best cv_combo={best_combo:.3f}"
    )


if __name__ == "__main__":
    main()
