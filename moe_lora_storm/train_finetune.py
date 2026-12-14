"""
EXP 02 - Generalist fine-tuning (B2).

Starts from the pretrained WSJ0-ChiME3 NCSN++M checkpoint (denoiser-only,
DiscriminativeModel) and keeps architecture / input / output / loss identical;
only the weights change.

    tr -> optimizer
    cv -> model selection (valid_loss)
    tt -> untouched, evaluated afterwards by scripts/exp01_enhance.py

Usage:
    python train_finetune.py --dry_run                     # 2 train batches, sanity only
    python train_finetune.py --max_epochs 1                # mini
    python train_finetune.py --max_epochs 20               # full
"""

import argparse
import csv
import json
import time
from glob import glob
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (Callback, EarlyStopping, ModelCheckpoint,
                                         TQDMProgressBar)
from pytorch_lightning.loggers import TensorBoardLogger
from torch_ema import ExponentialMovingAverage

from sgmse.data_module import SpecsDataModule      # noqa: F401  (needed by load_from_checkpoint)
from sgmse.model import DiscriminativeModel

# sgmse/model.py calls torch.autograd.set_detect_anomaly(True) at import time.
# Fine-tuning does not need it, and it costs 2-4x speed.
torch.autograd.set_detect_anomaly(False)

HP_KEYS = ["backbone", "sde", "n_fft", "hop_length", "num_frames", "window",
           "spec_factor", "spec_abs_exponent", "spatial_channels",
           "loss_type", "lr", "ema_decay", "t_eps", "num_eval_files"]


class EpochCSVLogger(Callback):
    """Per-epoch train/valid losses -> CSV (independent of TensorBoard)."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self.rows = []

    @staticmethod
    def _pick(metrics, *keys):
        for k in keys:
            if k in metrics:
                return float(metrics[k])
        return float("nan")

    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        row = {
            "epoch": trainer.current_epoch,
            "train_loss": self._pick(m, "train_loss_epoch", "train_loss"),
            "valid_loss": self._pick(m, "valid_loss"),
            "valid_pesq": self._pick(m, "ValidationPESQ"),
            "valid_estoi": self._pick(m, "ValidationESTOI"),
            "valid_sisdr": self._pick(m, "ValidationSISDR"),
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)

        # EMA health check: 0 updates means the EMA never followed the training
        ema = pl_module.ema
        diff = max((p.detach() - s.detach()).abs().max().item()
                   for p, s in zip(pl_module.parameters(), ema.shadow_params))
        print(f"[ema] num_updates={ema.num_updates}  max|param-ema|={diff:.3e}  "
              f"train_loss={row['train_loss']:.4f}  valid_loss={row['valid_loss']:.4f}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--base_dir", default="datasets/pvqd_split/audio")
    ap.add_argument("--format", default=None, help="override checkpoint format (leave empty)")
    ap.add_argument("--out_dir", default="checkpoints/exp02_generalist")
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default="exp02_generalist")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--accumulate_grad_batches", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_eval_files", type=int, default=8,
                    help="utterances of cv used for PESQ/ESTOI logging each epoch (0 = off)")
    ap.add_argument("--limit_train_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--limit_val_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--precision", type=int, default=32)
    ap.add_argument("--gradient_clip_val", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_ema_init", action="store_true",
                    help="keep the checkpoint EMA state instead of re-initialising it")
    ap.add_argument("--resume_ckpt", default=None,
                    help="resume an interrupted run from last.ckpt (restores epoch/optimizer/EMA)")
    ap.add_argument("--dry_run", action="store_true",
                    help="2 train batches + 1 val batch, then stop")
    return ap.parse_args()


def check_splits(base_dir: str):
    """wsj0 layout: <base_dir>/{tr,cv,tt}/{clean,noisy}/*.wav"""
    counts = {}
    for split in ("tr", "cv", "tt"):
        clean = sorted(glob(f"{base_dir}/{split}/clean/*.wav"))
        noisy = sorted(glob(f"{base_dir}/{split}/noisy/*.wav"))
        if not clean:
            raise SystemExit(f"no wavs under {base_dir}/{split}/clean")
        if len(clean) != len(noisy):
            raise SystemExit(f"{split}: {len(clean)} clean vs {len(noisy)} noisy")
        counts[split] = len(clean)
    return counts


def parse_batch_limit(value):
    """20 -> 20 batches (int); 0.2 -> 20% (float); 1.0 -> all batches."""
    value = str(value)
    return float(value) if "." in value else int(value)


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible - check --gres=gpu:1")
    device = torch.device("cuda")

    if args.dry_run:
        args.max_epochs = 1
        args.limit_train_batches = 2
        args.limit_val_batches = 1
        args.num_eval_files = 0
        args.num_workers = 0
        args.out_dir += "_dryrun"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = check_splits(args.base_dir)
    print(f"[data] tr={counts['tr']}  cv={counts['cv']}  tt={counts['tt']}  ({args.base_dir})")

    # ------------------------------------------------------------------ model
    print(f"[ckpt] {args.ckpt}")
    load_kwargs = dict(
        map_location="cpu",
        base_dir=args.base_dir,          # MUST override the (foreign) path in the ckpt
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        num_eval_files=args.num_eval_files,
        strict=True,
    )
    if args.format:
        load_kwargs["format"] = args.format
    model = DiscriminativeModel.load_from_checkpoint(args.ckpt, **load_kwargs)

    if model.data_module.format != "wsj0":
        raise SystemExit(f"checkpoint format={model.data_module.format}; "
                         f"pass --format wsj0 for the pvqd_split layout")
    if not getattr(model.dnn, "discriminative", False):
        raise SystemExit("checkpoint was not trained as a discriminative (denoiser-only) model")

    hp = model.hparams
    print("[hparams] " + "  ".join(f"{k}={hp[k]}" for k in HP_KEYS if k in hp))
    dm = model.data_module
    print(f"[data-module] n_fft={dm.n_fft} hop={dm.hop_length} frames={dm.num_frames} "
          f"spec_factor={dm.spec_factor} spec_abs_exponent={dm.spec_abs_exponent} "
          f"window_len={len(dm.window)}")

    # -------------------------------------------------------------- EMA setup
    # Params in the ckpt are the last *live* weights; the model we compare
    # against (EXP 01 B1) is model.eval(no_ema=False) == EMA weights.
    if args.resume_ckpt:
        args.no_ema_init = True
        print("[ema] resuming -> keep the EMA state stored in --ckpt")
    if args.no_ema_init:
        pass
    elif model._error_loading_ema:
        print("[ema][warn] checkpoint has no EMA state -> fine-tune from raw weights")
    else:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        print("[ema] live parameters <- checkpoint EMA weights (identical to EXP01 B1)")

    model = model.to(device)

    # fresh EMA and fresh optimizer over the current parameters
    if not args.no_ema_init:
        model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
        model._error_loading_ema = False
        with torch.no_grad():
            d = max((p.detach() - s.detach()).abs().max().item()
                    for p, s in zip(model.parameters(), model.ema.shadow_params))
        print(f"[ema] re-initialised, decay={model.ema_decay}, max|param-ema|={d:.3e}")

    model.lr = args.lr          # configure_optimizers() builds a fresh Adam
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {type(model).__name__}  trainable={n_train/1e6:.2f}M  "
          f"lr={args.lr}  bs={args.batch_size}x{args.accumulate_grad_batches}")

    # ---------------------------------------------------------------- trainer
    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="best",
        monitor="valid_loss", mode="min", save_top_k=1, save_last=False,save_weights_only=True,
        auto_insert_metric_name=False, verbose=True,
    )
    curve_cb = EpochCSVLogger(out_dir / "training_curves.csv")
    callbacks = [
        ckpt_cb,
        EarlyStopping(monitor="valid_loss", mode="min", patience=args.patience),
        TQDMProgressBar(refresh_rate=10),
        curve_cb,
    ]
    logger = TensorBoardLogger(save_dir=args.log_dir, name=args.log_name)

    trainer = pl.Trainer(
        accelerator="gpu", devices=1,
        max_epochs=args.max_epochs,
        precision=args.precision,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        num_sanity_val_steps=0,          # sanity val would trigger PESQ eval for nothing
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        default_root_dir=str(out_dir),
    )

    t0 = time.time()
    trainer.fit(model, ckpt_path=args.resume_ckpt)   # no ckpt_path => fresh optimizer/epoch
    wall = time.time() - t0

    meta = {
        "args": vars(args),
        "split_sizes": counts,
        "hparams": {k: str(hp[k]) for k in HP_KEYS if k in hp},
        "best_model_path": ckpt_cb.best_model_path,
        "best_valid_loss": (float(ckpt_cb.best_model_score)
                            if ckpt_cb.best_model_score is not None else None),
        "wall_time_s": wall,
        "epochs_done": trainer.current_epoch + 1,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {wall/60:.1f} min, epochs={meta['epochs_done']}, "
          f"best valid_loss={meta['best_valid_loss']}")

    if not args.dry_run and ckpt_cb.best_model_path:
        # save_weights_only=True + save_last=False: checkpoint is written to out_dir/best.ckpt
        print(f"[done] checkpoint -> {ckpt_cb.best_model_path}")
    elif args.dry_run:
        print(f"[dry_run] checkpoint -> {ckpt_cb.best_model_path}")


if __name__ == "__main__":
    main()