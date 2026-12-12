"""
EXP 04 - Dynamic LoRA-MoE training on VoiceBank-DEMAND (16 kHz).

Starts from the pretrained WSJ0-CHiME3 NCSN++M checkpoint (B1, DiscriminativeModel),
freezes all 27.34M backbone parameters (including Encoder + Bottleneck), attaches a
causal StatisticsPoolRouter (mean+std on all_modules[14] -> LN(512) -> Linear(512, E)),
and trains E=4, r=2 LoRA experts across the 11 decoder ResBlocks (22 x 3x3 convs):
  - LoRA experts: 538,624 params (1.970%)
  - Shared router:  3,076 params (0.011%)
  - Total trainable: 541,700 params (1.981% <= 2.0%)

Exports EXP05-ready `moe_adapter.pt` ({config, experts, gate, ema, base_ckpt, metrics})
and verifies bit-exact FP32 reload equivalence against a fresh B1 model.

Usage:
    python train_lora_moe.py --dry_run
    python train_lora_moe.py --routing soft --num_experts 4 --rank 2 --alpha 4 --batch_size 8
    python train_lora_moe.py --routing top2 --num_experts 4 --rank 2 --alpha 4 --batch_size 8
"""

import argparse
import csv
import json
import os
import time
from glob import glob
from pathlib import Path

import numpy as np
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

from sgmse.data_module import SpecsDataModule  # noqa: F401
from sgmse.lora_moe import (
    compute_router_aux_losses,
    compute_routing_diagnostics,
    extract_moe_adapter_payload,
    inject_lora_moe,
    load_moe_adapter_into_model,
    moe_delta_norm,
)
from sgmse.model import DiscriminativeModel

# Disable autograd anomaly detection enabled at import time in sgmse/model.py
torch.autograd.set_detect_anomaly(False)

HP_KEYS = [
    "backbone", "sde", "n_fft", "hop_length", "num_frames", "window",
    "spec_factor", "spec_abs_exponent", "spatial_channels",
    "loss_type", "lr", "ema_decay", "t_eps", "num_eval_files",
]


class MoEDiscriminativeModel(DiscriminativeModel):
    """
    DiscriminativeModel subclass with dynamic LoRA-MoE routing, auxiliary
    load-balancing losses, and explicit gate_override / return_gate support.

    Default `forward(y)` returns `x_hat` (preserving full compatibility with
    DiscriminativeModel.enhance() and evaluate_model()); pass `return_gate=True`
    or call `forward_with_gate(y, gate_override=...)` to obtain `(x_hat, g)`.
    """

    def configure_moe_training(
        self,
        lr_lora: float,
        lr_gate: float,
        lambda_bal: float = 0.5,
        lambda_z: float = 1e-3,
        lambda_ent: float = 0.0,
    ):
        self.lr = float(lr_lora)
        self.lr_gate = float(lr_gate)
        self.lambda_bal = float(lambda_bal)
        self.lambda_z = float(lambda_z)
        self.lambda_ent = float(lambda_ent)
        self._last_gate = None
        self._last_logits = None
        self._val_gates = []

    def configure_optimizers(self):
        lora_params, gate_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("moe_router."):
                gate_params.append(p)
            else:
                lora_params.append(p)
        if not lora_params:
            raise RuntimeError("No trainable LoRA parameters found; call inject_lora_moe() first.")
        groups = [{"params": lora_params, "lr": self.lr, "weight_decay": 0.0}]
        if gate_params:
            groups.append({"params": gate_params, "lr": getattr(self, "lr_gate", self.lr), "weight_decay": 0.0})
        return torch.optim.Adam(groups)

    def forward(self, y, gate_override=None, return_gate: bool = False):
        if hasattr(self, "moe_ctx") and self.moe_ctx is not None:
            self.moe_ctx.clear()
            self.moe_ctx.gate_override = gate_override
        try:
            x_hat = super().forward(y)
            g = self.moe_ctx.weights if hasattr(self, "moe_ctx") else None
            logits = self.moe_ctx.logits if hasattr(self, "moe_ctx") else None
            self._last_gate = g
            self._last_logits = logits
        finally:
            if hasattr(self, "moe_ctx") and self.moe_ctx is not None:
                self.moe_ctx.clear()
        if return_gate:
            return x_hat, g
        return x_hat

    def forward_with_gate(self, y, gate_override=None):
        return self.forward(y, gate_override=gate_override, return_gate=True)

    def training_step(self, batch, batch_idx):
        X, Y = batch
        Xhat, g = self.forward_with_gate(Y)
        mse = self._loss(X, Xhat)

        aux = compute_router_aux_losses(
            self._last_logits, g, routing=self.moe_router.routing
        )
        total_loss = (
            mse
            + self.lambda_bal * aux["bal_loss"]
            + self.lambda_z * aux["z_loss"]
            + self.lambda_ent * aux["ent_sample"]
        )
        if self.moe_router.use_ema_bias:
            self.moe_router.update_ema_bias(g)

        bs = self.data_module.batch_size
        self.log("train_loss", total_loss, on_step=True, on_epoch=True, batch_size=bs)
        self.log("train_mse", mse, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train_bal", aux["bal_loss"], on_step=False, on_epoch=True, batch_size=bs)
        self.log("train_z", aux["z_loss"], on_step=False, on_epoch=True, batch_size=bs)

        # Clear cached tensors to avoid retaining graph between steps
        self._last_gate = None
        self._last_logits = None
        return {
            "loss": total_loss,
            "mse": mse.detach(),
            "bal": aux["bal_loss"].detach(),
            "z": aux["z_loss"].detach(),
        }

    def validation_step(self, batch, batch_idx):
        # Pure MSE validation loss for 100% apples-to-apples comparison with Stage 1 E=1 r=8
        loss = super().validation_step(batch, batch_idx)
        if self._last_gate is not None:
            self._val_gates.append(self._last_gate.detach().cpu().numpy())
        self._last_gate = None
        self._last_logits = None
        return loss


class MoEEpochCSVLogger(Callback):
    """Logs per-epoch MSE, auxiliary losses, EMA drift, delta norm, and full-cv routing stats."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self.rows = []
        self._tr_mse_sum = 0.0
        self._tr_bal_sum = 0.0
        self._tr_z_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    @staticmethod
    def _pick(metrics, *keys):
        for k in keys:
            if k in metrics:
                return float(metrics[k])
        return float("nan")

    def on_train_epoch_start(self, trainer, pl_module):
        self._tr_mse_sum = 0.0
        self._tr_bal_sum = 0.0
        self._tr_z_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if isinstance(outputs, dict) and "mse" in outputs:
            self._tr_mse_sum += float(outputs["mse"].item())
            self._tr_bal_sum += float(outputs["bal"].item())
            self._tr_z_sum += float(outputs["z"].item())
            self._tr_n += 1

    def on_validation_epoch_start(self, trainer, pl_module):
        pl_module._val_gates = []
        if trainer.sanity_checking:
            return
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
        n = max(self._tr_n, 1)
        tr_mse = self._tr_mse_sum / n if self._tr_n > 0 else float("nan")
        tr_bal = self._tr_bal_sum / n if self._tr_n > 0 else float("nan")
        tr_z = self._tr_z_sum / n if self._tr_n > 0 else float("nan")

        if pl_module._val_gates:
            w_all = np.concatenate(pl_module._val_gates, axis=0)
            diag = compute_routing_diagnostics(w_all)
        else:
            diag = {
                "usage_min": float("nan"),
                "usage_max": float("nan"),
                "norm_entropy_sample": float("nan"),
                "norm_entropy_batch": float("nan"),
                "hard_usage": [],
                "soft_usage": [],
                "weight_std": [],
            }

        ema = pl_module.ema
        dw_norm = moe_delta_norm(pl_module)
        row = {
            "epoch": trainer.current_epoch,
            "train_mse": tr_mse,
            "train_bal": tr_bal,
            "train_z": tr_z,
            "valid_loss": self._pick(m, "valid_loss"),
            "valid_pesq": self._pick(m, "ValidationPESQ"),
            "valid_estoi": self._pick(m, "ValidationESTOI"),
            "valid_sisdr": self._pick(m, "ValidationSISDR"),
            "usage_min": diag["usage_min"],
            "usage_max": diag["usage_max"],
            "norm_ent_sample": diag["norm_entropy_sample"],
            "norm_ent_batch": diag["norm_entropy_batch"],
            "hard_usage": json.dumps([round(x, 4) for x in diag["hard_usage"]]),
            "soft_usage": json.dumps([round(x, 4) for x in diag["soft_usage"]]),
            "weight_std": json.dumps([round(x, 4) for x in diag["weight_std"]]),
            "ema_updates": int(ema.num_updates) if ema.num_updates is not None else 0,
            "ema_max_diff": self._ema_diff,
            "moe_delta_norm": dw_norm,
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)

        print(
            f"[epoch {row['epoch']:2d}] tr_mse={tr_mse:.3f} bal={tr_bal:.4f} | "
            f"val_mse={row['valid_loss']:.4f} | "
            f"usage={row['hard_usage']} H_s={row['norm_ent_sample']:.3f} H_b={row['norm_ent_batch']:.3f} | "
            f"ema_diff={self._ema_diff:.2e} ||dW||={dw_norm:.3f}"
        )


def parse_batch_limit(value):
    value = str(value)
    return float(value) if "." in value else int(value)


def parse_args():
    ap = argparse.ArgumentParser(description="EXP04: Dynamic LoRA-MoE on VoiceBank-DEMAND")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--allow_non_b1_ckpt", action="store_true")
    ap.add_argument("--base_dir", default="datasets/vbd_16k/audio")
    ap.add_argument("--format", default=None)
    ap.add_argument("--out_dir", default="checkpoints/exp04_vbd_moe_soft_e4_r2")
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default=None)

    # MoE + LoRA hyperparameters (strict <=2% default: dec_all E=4 r=2 + LN->Linear = 541,700 = 1.981%)
    ap.add_argument("--num_experts", type=int, default=4)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=4.0, help="keep alpha/r = 2.0 to match Stage 1 r=8 alpha=16")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--routing", default="soft", choices=("soft", "top2"))
    ap.add_argument("--gate_hidden", type=int, default=0, help="0=LN->Linear(512,E) (3,076 params); 64/128=MLP")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--noisy_gate_std", type=float, default=0.0, help="optional exploration noise during training")
    ap.add_argument("--shared_enc_rank", type=int, default=0, help=">0 enables shared Encoder+Bottleneck LoRA ablation")
    ap.add_argument("--shared_enc_alpha", type=float, default=None)

    # Auxiliary collapse-prevention hyperparameters
    ap.add_argument("--lambda_bal", type=float, default=0.5, help="Switch load-balancing weight (scaled to ~30-50 MSE)")
    ap.add_argument("--lambda_z", type=float, default=1e-3, help="Router z-loss weight")
    ap.add_argument("--lambda_ent", type=float, default=0.0, help="Optional per-sample low-entropy weight")
    ap.add_argument("--use_ema_bias", action="store_true", help="Enable DeepSeek-V3 aux-loss-free EMA bias")
    ap.add_argument("--ema_bias_rate", type=float, default=1e-3)

    # Training hyperparameters (matched bs=8 between Stage 1 & Stage 2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_gate", type=float, default=None, help="defaults to --lr")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accumulate_grad_batches", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_eval_files", type=int, default=8)
    ap.add_argument("--limit_train_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--limit_val_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--precision", type=int, default=32)
    ap.add_argument("--gradient_clip_val", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep_raw_ckpt", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args()


def check_splits(base_dir: str):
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


def export_and_verify_moe_adapter(
    model: MoEDiscriminativeModel,
    best_raw_ckpt: Path,
    out_dir: Path,
    moe_info: dict,
    base_ckpt_path: str,
    best_valid_loss: float,
    device: torch.device,
    lr: float,
    keep_raw_ckpt: bool = False,
) -> dict:
    """
    1. Reload best Lightning checkpoint into `model` and activate EMA eval weights.
    2. Export standardized `moe_adapter.pt` ({config, experts, gate, ema, base_ckpt, metrics})
       + `moe_config.json`.
    3. Verify exact FP32 reload equivalence on a fresh B1 model + `load_moe_adapter_into_model`.
    """
    raw_best = torch.load(str(best_raw_ckpt), map_location="cpu")

    model.ema.collected_params = None
    model.train(True, no_ema=True)
    model = model.to("cpu")
    model.load_state_dict(raw_best["state_dict"], strict=True)
    if "ema" in raw_best and raw_best["ema"] is not None:
        model.ema.load_state_dict(raw_best["ema"])
        model._error_loading_ema = False
    else:
        raise RuntimeError(f"Missing EMA state in {best_raw_ckpt}")

    model = model.to(device)
    model.eval(no_ema=False)

    final_dw_norm = moe_delta_norm(model)
    payload = extract_moe_adapter_payload(
        model=model,
        config=moe_info,
        base_ckpt=base_ckpt_path,
        metrics={
            "best_valid_loss": best_valid_loss,
            "epoch": raw_best.get("epoch"),
            "global_step": raw_best.get("global_step"),
            "final_moe_delta_norm": final_dw_norm,
        },
    )
    adapter_path = out_dir / "moe_adapter.pt"
    torch.save(payload, str(adapter_path))
    (out_dir / "moe_config.json").write_text(
        json.dumps(moe_info, indent=2), encoding="utf-8"
    )
    adapter_mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[export] saved moe_adapter.pt -> {adapter_path} ({adapter_mb:.2f} MB)")

    # FP32 reload verification (disable TF32 strictly during check)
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
            y_ref, g_ref = model.forward_with_gate(dummy_y)
            y_ref = y_ref.detach().cpu()
            g_ref = g_ref.detach().cpu()

        # Reload fresh B1 + B1 EMA + saved moe_adapter.pt
        check_model = MoEDiscriminativeModel.load_from_checkpoint(
            base_ckpt_path,
            map_location="cpu",
            base_dir=".",
            batch_size=1,
            num_workers=0,
            num_eval_files=0,
            lr=lr,
            strict=True,
        )
        if not check_model._error_loading_ema:
            with torch.no_grad():
                check_model.ema.copy_to(list(check_model.parameters()))
        reloaded_payload = torch.load(str(adapter_path), map_location="cpu")
        load_moe_adapter_into_model(check_model, reloaded_payload)
        check_model = check_model.to(device)
        check_model.eval(no_ema=True)  # weights in moe_adapter.pt are already EMA-smoothed

        with torch.no_grad():
            y_chk, g_chk = check_model.forward_with_gate(dummy_y)
            y_chk = y_chk.detach().cpu()
            g_chk = g_chk.detach().cpu()

        max_y_diff = float((y_ref - y_chk).abs().max().item())
        max_g_diff = float((g_ref - g_chk).abs().max().item())
        print(f"[verify] reload FP32 max|y_diff|={max_y_diff:.3e}  max|g_diff|={max_g_diff:.3e}")
        assert max_y_diff < 1e-5, f"MoE reload output mismatch: {max_y_diff:.3e}"
        assert max_g_diff < 1e-6, f"MoE reload gate mismatch: {max_g_diff:.3e}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    del check_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not keep_raw_ckpt and best_raw_ckpt.is_file():
        os.remove(best_raw_ckpt)
        print(f"[export] removed temporary raw checkpoint {best_raw_ckpt}")

    return {
        "adapter_path": str(adapter_path),
        "adapter_size_mb": round(adapter_mb, 3),
        "final_moe_delta_norm": final_dw_norm,
        "verify_max_y_diff": max_y_diff,
        "verify_max_g_diff": max_g_diff,
    }


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    if not args.allow_non_b1_ckpt and "exp02" in args.ckpt.lower():
        raise SystemExit(
            f"[error] Refusing to start EXP04 from '{args.ckpt}'. Start from B1 pretrained ckpt."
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
    lr_gate = args.lr if args.lr_gate is None else args.lr_gate

    counts = check_splits(args.base_dir)
    print(f"[data] tr={counts['tr']}  cv={counts['cv']}  tt={counts['tt']}  ({args.base_dir})")

    # 1) Load B1 pretrained checkpoint (strict=True)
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
    model = MoEDiscriminativeModel.load_from_checkpoint(args.ckpt, **load_kwargs)

    if model.data_module.format != "wsj0":
        raise SystemExit(f"checkpoint format={model.data_module.format}; pass --format wsj0")
    if not getattr(model.dnn, "discriminative", False):
        raise SystemExit("checkpoint is not discriminative (denoiser-only)")

    hp = model.hparams
    print("[hparams] " + "  ".join(f"{k}={hp[k]}" for k in HP_KEYS if k in hp))

    # 2) Copy B1 EMA -> live params
    if model._error_loading_ema:
        print("[ema][warn] checkpoint has no EMA state -> adapting from live weights")
    else:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        print("[ema] live parameters <- B1 checkpoint EMA weights")

    # 3) Freeze backbone + inject LoRA-MoE
    _, _, moe_info = inject_lora_moe(
        model,
        num_experts=args.num_experts,
        r=args.rank,
        alpha=args.alpha,
        dropout=args.lora_dropout,
        routing=args.routing,
        gate_hidden=args.gate_hidden,
        temperature=args.temperature,
        noisy_gate_std=args.noisy_gate_std,
        use_ema_bias=args.use_ema_bias,
        ema_bias_rate=args.ema_bias_rate,
        shared_enc_rank=args.shared_enc_rank,
        shared_enc_alpha=args.shared_enc_alpha,
    )
    assert moe_delta_norm(model) == 0.0, "MoE LoRA delta must be exactly 0 at init!"
    print(
        f"[moe] routing={moe_info['routing']}  E={moe_info['num_experts']}  "
        f"r={moe_info['rank']}  alpha={moe_info['alpha']} (scale={moe_info['scaling']})  "
        f"gate_hidden={moe_info['gate_hidden']}  shared_enc_r={moe_info['shared_enc_rank']}"
    )
    print(
        f"[moe] params: experts={moe_info['moe_lora_params']:,}  "
        f"shared_enc={moe_info['shared_enc_params']:,}  "
        f"router={moe_info['gate_params']:,}  "
        f"total={moe_info['trainable_params']:,} / {moe_info['base_params']:,} "
        f"({moe_info['trainable_pct']:.3f}%)"
    )

    # 4) Move to GPU, rebuild EMA over all params, configure MoE optimizer & losses
    model = model.to(device)
    model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
    model._error_loading_ema = False
    model.configure_moe_training(
        lr_lora=args.lr,
        lr_gate=lr_gate,
        lambda_bal=args.lambda_bal,
        lambda_z=args.lambda_z,
        lambda_ent=args.lambda_ent,
    )
    print(
        f"[train] lr={args.lr} lr_gate={lr_gate} bs={args.batch_size}x{args.accumulate_grad_batches} "
        f"lambda_bal={args.lambda_bal} lambda_z={args.lambda_z} lambda_ent={args.lambda_ent} "
        f"ema_bias={args.use_ema_bias}"
    )

    # 5) Train
    for stale in out_dir.glob("best_moe*.ckpt"):
        stale.unlink()

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best_moe",
        monitor="valid_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
        verbose=True,
    )
    curve_cb = MoEEpochCSVLogger(out_dir / "training_curves.csv")
    callbacks = [
        ckpt_cb,
        EarlyStopping(monitor="valid_loss", mode="min", patience=args.patience),
        TQDMProgressBar(refresh_rate=20),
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
        log_every_n_steps=20,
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

    export_info = {}
    if ckpt_cb.best_model_path:
        export_info = export_and_verify_moe_adapter(
            model=model,
            best_raw_ckpt=Path(ckpt_cb.best_model_path),
            out_dir=out_dir,
            moe_info=moe_info,
            base_ckpt_path=args.ckpt,
            best_valid_loss=best_valid_loss,
            device=device,
            lr=args.lr,
            keep_raw_ckpt=args.keep_raw_ckpt,
        )

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )

    meta = {
        "args": vars(args),
        "split_sizes": counts,
        "hparams": {k: str(hp[k]) for k in HP_KEYS if k in hp},
        "moe": moe_info,
        "export": export_info,
        "best_valid_loss": best_valid_loss,
        "wall_time_s": wall,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "epochs_done": trainer.current_epoch + 1,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[done] {wall / 60:.1f} min, epochs={meta['epochs_done']}, "
        f"best valid_loss={meta['best_valid_loss']}, peak_vram={peak_vram_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
