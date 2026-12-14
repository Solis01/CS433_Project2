"""
EXP 03 - Parameter-Efficient Pathology Adaptation (Single LoRA).

Starts from the pretrained WSJ0-CHiME3 NCSN++M checkpoint (B1, denoiser-only
DiscriminativeModel), freezes all 27.34M backbone parameters, and trains
low-rank LoRA adapters on PVQD using the exact same split / loss / early-stopping
protocol as EXP 02 (Full FT).

At the end of training, exports:
  1. <out_dir>/lora_adapter.pt  (~1 MB lightweight trainable adapter weights)
  2. <out_dir>/lora_config.json (human-readable LoRA configuration & param stats)
  3. <out_dir>/best.ckpt        (EMA-merged standard DiscriminativeModel checkpoint,
                                 drop-in compatible with scripts/exp01_enhance.py,
                                 verified numerically against the unmerged LoRA model)

Usage:
    python train_lora.py --dry_run                              # 2 train batches sanity check
    python train_lora.py --target dec_all --rank 4 --lr 1e-4    # Primary EXP03 (B)
    python train_lora.py --target attn_only --rank 4 --lr 1e-4  # Negative control (A)
"""

import argparse
import csv
import json
import os
import time
from glob import glob
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger
from torch_ema import ExponentialMovingAverage

from sgmse.data_module import SpecsDataModule  # noqa: F401 (needed by load_from_checkpoint)
from sgmse.lora import (
    LORA_PRESETS,
    extract_trainable_state_dict,
    inject_lora,
    lora_delta_norm,
    merge_and_unload_lora,
)
from sgmse.model import DiscriminativeModel

# sgmse/model.py calls torch.autograd.set_detect_anomaly(True) at import time.
# Disable it for 2-4x speedup, matching train_finetune.py.
torch.autograd.set_detect_anomaly(False)

HP_KEYS = [
    "backbone", "sde", "n_fft", "hop_length", "num_frames", "window",
    "spec_factor", "spec_abs_exponent", "spatial_channels",
    "loss_type", "lr", "ema_decay", "t_eps", "num_eval_files",
]


class LoRADiscriminativeModel(DiscriminativeModel):
    """
    DiscriminativeModel subclass that optimizes only requires_grad=True parameters
    with weight_decay=0.0 (avoiding Adam state allocation on 27M frozen weights).
    """

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters found; inject_lora() must be called first.")
        return torch.optim.Adam(trainable, lr=self.lr, weight_decay=0.0)


class LoRAEpochCSVLogger(Callback):
    """
    Accurate per-epoch train/valid/EMA/LoRA logger -> CSV.

    Fixes two edge cases from train_finetune.py's logger:
      1. Computes exact epoch-mean train_loss from training batch outputs (so epoch 0
         does not log a single-batch step loss).
      2. Measures EMA drift between live training weights (ema.collected_params) and
         EMA shadow weights (ema.shadow_params) while in validation eval() mode.
    """

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self.rows = []
        self._tr_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    @staticmethod
    def _pick(metrics, *keys):
        for k in keys:
            if k in metrics:
                return float(metrics[k])
        return float("nan")

    def on_train_epoch_start(self, trainer, pl_module):
        self._tr_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None:
            return
        loss_t = outputs["loss"] if isinstance(outputs, dict) else outputs
        if torch.is_tensor(loss_t):
            self._tr_sum += float(loss_t.detach().item())
            self._tr_n += 1

    def on_validation_epoch_start(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        # Measure live vs EMA drift BEFORE validation_step(0) -> evaluate_model()
        # calls model.eval() a second time and overwrites ema.collected_params.
        ema = pl_module.ema
        ref_params = (
            ema.collected_params
            if getattr(ema, "collected_params", None) is not None
            else list(pl_module.parameters())
        )
        self._ema_diff = max(
            (p.detach() - s.detach()).abs().max().item()
            for p, s in zip(ref_params, ema.shadow_params)
        )

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        train_loss = (
            self._tr_sum / self._tr_n
            if self._tr_n > 0
            else self._pick(m, "train_loss_epoch", "train_loss")
        )

        ema = pl_module.ema
        ema_diff = self._ema_diff
        dw_norm = lora_delta_norm(pl_module)

        row = {
            "epoch": trainer.current_epoch,
            "train_loss": train_loss,
            "valid_loss": self._pick(m, "valid_loss"),
            "valid_pesq": self._pick(m, "ValidationPESQ"),
            "valid_estoi": self._pick(m, "ValidationESTOI"),
            "valid_sisdr": self._pick(m, "ValidationSISDR"),
            "ema_updates": int(ema.num_updates) if ema.num_updates is not None else 0,
            "ema_max_diff": ema_diff,
            "lora_delta_norm": dw_norm,
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)

        print(
            f"[epoch {row['epoch']:2d}] train_loss={row['train_loss']:.4f}  "
            f"valid_loss={row['valid_loss']:.4f}  ema_updates={row['ema_updates']}  "
            f"max|live-ema|={ema_diff:.3e}  lora_||dW||_F={dw_norm:.4f}"
        )


def parse_batch_limit(value):
    """20 -> 20 batches (int); 0.2 -> 20% (float); 1.0 -> all batches."""
    value = str(value)
    return float(value) if "." in value else int(value)


def parse_args():
    ap = argparse.ArgumentParser(description="EXP03: Single-LoRA adaptation of NCSN++M")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt",
                    help="B1 pretrained checkpoint (must NOT be EXP02 full-FT ckpt)")
    ap.add_argument("--allow_non_b1_ckpt", action="store_true",
                    help="bypass safety check if intentionally starting from a non-B1 checkpoint")
    ap.add_argument("--base_dir", default="datasets/pvqd_split/audio")
    ap.add_argument("--format", default=None, help="override checkpoint format (leave empty)")
    ap.add_argument("--out_dir", default="checkpoints/exp03_lora_dec_all_r4")
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default=None)

    # LoRA hyperparameters
    ap.add_argument("--target", default="dec_all", choices=sorted(LORA_PRESETS),
                    help="LoRA placement preset (default: dec_all = 11 decoder ResBlocks / 22 conv3x3)")
    ap.add_argument("--rank", type=int, default=4, help="LoRA rank r")
    ap.add_argument("--alpha", type=float, default=4.0, help="LoRA scaling alpha (scale = alpha / r)")
    ap.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA input dropout")

    # Training hyperparameters (aligned with EXP02 except higher default lr for LoRA)
    ap.add_argument("--lr", type=float, default=1e-4)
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
    ap.add_argument("--keep_unmerged", action="store_true",
                    help="keep intermediate best_lora.ckpt after exporting merged best.ckpt")
    ap.add_argument("--dry_run", action="store_true",
                    help="2 train batches + 1 val batch + merge export verification, then stop")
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


def export_and_verify_merged_checkpoint(
    model: LoRADiscriminativeModel,
    best_lora_ckpt_path: Path,
    out_dir: Path,
    lora_info: dict,
    base_ckpt_path: str,
    best_valid_loss: float,
    device: torch.device,
    lr: float,
    keep_unmerged: bool = False,
) -> dict:
    """
    1. Reload best LoRA checkpoint into `model` and copy EMA weights into live params.
    2. Save lightweight `lora_adapter.pt` + `lora_config.json`.
    3. Record reference forward pass output BEFORE merging.
    4. Merge LoRA layers in-place back into plain nn.Conv2d / NIN, rebuild matching EMA,
       and save standard Lightning `best.ckpt`.
    5. Reload `best.ckpt` via vanilla `DiscriminativeModel.load_from_checkpoint(..., strict=True)`
       with `eval(no_ema=False)` (identical to scripts/exp01_enhance.py) and assert output equivalence.
    """
    raw_best = torch.load(str(best_lora_ckpt_path), map_location="cpu")

    # Reset any lingering eval EMA buffer before loading state_dict
    model.ema.collected_params = None
    model.train(True, no_ema=True)
    model = model.to("cpu")
    model.load_state_dict(raw_best["state_dict"], strict=True)
    if "ema" in raw_best and raw_best["ema"] is not None:
        model.ema.load_state_dict(raw_best["ema"])
        model._error_loading_ema = False
    else:
        raise RuntimeError(f"Expected EMA state in {best_lora_ckpt_path}")

    # Move to GPU and activate EMA eval weights
    model = model.to(device)
    model.eval(no_ema=False)

    # 1) Save lightweight standalone adapter (EMA-smoothed trainable weights only)
    adapter_state = extract_trainable_state_dict(model)
    adapter_path = out_dir / "lora_adapter.pt"
    torch.save(
        {
            "adapter_state_dict": adapter_state,
            "lora_config": lora_info,
            "base_ckpt": base_ckpt_path,
            "epoch": raw_best.get("epoch"),
            "global_step": raw_best.get("global_step"),
            "best_valid_loss": best_valid_loss,
        },
        str(adapter_path),
    )
    (out_dir / "lora_config.json").write_text(
        json.dumps(lora_info, indent=2), encoding="utf-8"
    )
    adapter_mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[export] saved lightweight adapter -> {adapter_path} ({adapter_mb:.2f} MB)")

    # 2) Reference forward pass BEFORE merging (under EMA eval weights)
    # Disable TF32 strictly during the numerical equivalence check: on Hopper/Ampere
    # GPUs, TF32 (10-bit mantissa) causes ~1e-3 rounding differences between separate
    # (base + B(A(x))) vs fused (W + B@A) cuDNN convolutions across 22 layers.
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        dummy_y = torch.complex(
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
        )
        with torch.no_grad():
            y_ref = model(dummy_y).detach().cpu()
        final_dw_norm = lora_delta_norm(model)

        # 3) Merge EMA-smoothed LoRA weights permanently into base layers
        # Clear collected_params so model.train() never restores pre-EMA weights later.
        model.ema.collected_params = None
        n_merged = merge_and_unload_lora(model)
        assert n_merged == lora_info["num_wrapped_layers"], (
            f"Expected to merge {lora_info['num_wrapped_layers']} layers, merged {n_merged}"
        )

        # Move merged standard model to CPU and build a 100%-matched EMA state
        model = model.to("cpu")
        merged_ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
        merged_ckpt_path = out_dir / "best.ckpt"
        merged_ckpt = {
            "epoch": raw_best.get("epoch", 0),
            "global_step": raw_best.get("global_step", 0),
            "pytorch-lightning_version": raw_best.get("pytorch-lightning_version", pl.__version__),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "hparams_name": raw_best.get("hparams_name", "kwargs"),
            "hyper_parameters": raw_best["hyper_parameters"],
            "ema": merged_ema.state_dict(),
            "lora_meta": lora_info,
        }
        torch.save(merged_ckpt, str(merged_ckpt_path))
        print(
            f"[export] merged {n_merged} LoRA layers (||dW||_F={final_dw_norm:.4f}) -> {merged_ckpt_path}"
        )

        # 4) Verify drop-in compatibility with scripts/exp01_enhance.py loading recipe
        check_model = DiscriminativeModel.load_from_checkpoint(
            str(merged_ckpt_path),
            map_location="cpu",
            base_dir=".",
            batch_size=1,
            num_workers=0,
            num_eval_files=0,
            lr=lr,
            strict=True,
        )
        check_model.eval(no_ema=False)
        check_model = check_model.to(device)
        with torch.no_grad():
            y_merged = check_model(dummy_y).detach().cpu()
        max_diff = float((y_ref - y_merged).abs().max().item())
        print(f"[verify] merged vs unmerged LoRA max|diff| (FP32) = {max_diff:.3e}")
        assert max_diff < 1e-4, f"Merged checkpoint verification failed: max|diff|={max_diff:.3e}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    del check_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not keep_unmerged and best_lora_ckpt_path.is_file():
        os.remove(best_lora_ckpt_path)
        print(f"[export] removed temporary unmerged checkpoint {best_lora_ckpt_path}")

    return {
        "merged_ckpt_path": str(merged_ckpt_path),
        "adapter_path": str(adapter_path),
        "adapter_size_mb": round(adapter_mb, 3),
        "final_lora_delta_norm": final_dw_norm,
        "merge_verify_max_diff": max_diff,
    }


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    if not args.allow_non_b1_ckpt and "exp02" in args.ckpt.lower():
        raise SystemExit(
            f"[error] Refusing to start EXP03 from '{args.ckpt}' (looks like EXP02 Full FT). "
            "EXP03 must start from B1 pretrained checkpoints/wsj0_chime3_ncsnppm.ckpt "
            "(pass --allow_non_b1_ckpt only if you intentionally want to override)."
        )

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
    log_name = args.log_name or out_dir.name

    counts = check_splits(args.base_dir)
    print(f"[data] tr={counts['tr']}  cv={counts['cv']}  tt={counts['tt']}  ({args.base_dir})")

    # ------------------------------------------------------------------ 1) Load B1 (strict=True)
    print(f"[ckpt] {args.ckpt}")
    load_kwargs = dict(
        map_location="cpu",
        base_dir=args.base_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        num_eval_files=args.num_eval_files,
        strict=True,
    )
    if args.format:
        load_kwargs["format"] = args.format
    model = LoRADiscriminativeModel.load_from_checkpoint(args.ckpt, **load_kwargs)

    if model.data_module.format != "wsj0":
        raise SystemExit(
            f"checkpoint format={model.data_module.format}; pass --format wsj0 for pvqd_split"
        )
    if not getattr(model.dnn, "discriminative", False):
        raise SystemExit("checkpoint was not trained as a discriminative (denoiser-only) model")

    hp = model.hparams
    print("[hparams] " + "  ".join(f"{k}={hp[k]}" for k in HP_KEYS if k in hp))

    # ------------------------------------------------------------------ 2) Copy B1 EMA -> live
    if model._error_loading_ema:
        print("[ema][warn] checkpoint has no EMA state -> adapting from raw live weights")
    else:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        print("[ema] live parameters <- B1 checkpoint EMA weights (identical to EXP01 B1)")

    # ------------------------------------------------------------------ 3) Freeze + inject LoRA
    lora_info = inject_lora(
        model,
        preset=args.target,
        r=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout,
    )
    assert lora_delta_norm(model) == 0.0, "LoRA delta must be exactly 0 at initialization!"
    print(
        f"[lora] preset={lora_info['preset']}  r={lora_info['rank']}  alpha={lora_info['alpha']}  "
        f"dropout={lora_info['dropout']}  wrapped={lora_info['num_wrapped_layers']} layers  "
        f"trainable={lora_info['trainable_params']:,} / {lora_info['base_params']:,} "
        f"({lora_info['trainable_pct']:.3f}%)"
    )
    if lora_info["unfrozen_head_params"] > 0:
        print(
            f"[lora]   breakdown: lora={lora_info['lora_params']:,}  "
            f"unfrozen_heads/io={lora_info['unfrozen_head_params']:,}"
        )

    # ------------------------------------------------------------------ 4) Move to GPU & fresh EMA
    model = model.to(device)
    model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
    model._error_loading_ema = False
    model.lr = args.lr
    print(
        f"[model] {type(model).__name__}  lr={args.lr}  "
        f"bs={args.batch_size}x{args.accumulate_grad_batches}  ema_decay={model.ema_decay}"
    )

    # ------------------------------------------------------------------ 5) Train
    # Clean any stale best_lora*.ckpt in out_dir to avoid Lightning -v1 suffixing
    for stale in out_dir.glob("best_lora*.ckpt"):
        stale.unlink()

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best_lora",
        monitor="valid_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
        verbose=True,
    )
    curve_cb = LoRAEpochCSVLogger(out_dir / "training_curves.csv")
    callbacks = [
        ckpt_cb,
        EarlyStopping(monitor="valid_loss", mode="min", patience=args.patience),
        TQDMProgressBar(refresh_rate=10),
        curve_cb,
    ]
    logger = TensorBoardLogger(save_dir=args.log_dir, name=log_name)

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.max_epochs,
        precision=args.precision,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        default_root_dir=str(out_dir),
    )

    t0 = time.time()
    trainer.fit(model)
    wall = time.time() - t0

    best_valid_loss = (
        float(ckpt_cb.best_model_score)
        if ckpt_cb.best_model_score is not None
        else None
    )

    # ------------------------------------------------------------------ 6) Export merged best.ckpt
    export_info = {}
    if ckpt_cb.best_model_path:
        export_info = export_and_verify_merged_checkpoint(
            model=model,
            best_lora_ckpt_path=Path(ckpt_cb.best_model_path),
            out_dir=out_dir,
            lora_info=lora_info,
            base_ckpt_path=args.ckpt,
            best_valid_loss=best_valid_loss,
            device=device,
            lr=args.lr,
            keep_unmerged=args.keep_unmerged,
        )

    meta = {
        "args": vars(args),
        "split_sizes": counts,
        "hparams": {k: str(hp[k]) for k in HP_KEYS if k in hp},
        "lora": lora_info,
        "export": export_info,
        "best_model_path": export_info.get("merged_ckpt_path", ckpt_cb.best_model_path),
        "best_valid_loss": best_valid_loss,
        "wall_time_s": wall,
        "epochs_done": trainer.current_epoch + 1,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[done] {wall / 60:.1f} min, epochs={meta['epochs_done']}, "
        f"best valid_loss={meta['best_valid_loss']}"
    )
    if export_info:
        print(f"[done] merged checkpoint -> {export_info['merged_ckpt_path']}")
        print(f"[done] adapter weights   -> {export_info['adapter_path']}")


if __name__ == "__main__":
    main()
