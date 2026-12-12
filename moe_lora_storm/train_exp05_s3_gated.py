"""
EXP 05 - S3-Gated Unified Model Training (Frozen VBD-MoE + Pathology Residual LoRA + 1D Domain Gate).

Unified forward equation:
    y = W_B1 x + sum_{e=1}^4 g_e(h_14) dW_e^VBD x + gamma(h_14) dW^path x

Two-step training pipeline (zero edits to any EXP01-04 file):
  Step 1 (Pathology Residual LoRA on PVQD):
    - Load frozen B1 pretrained weights (EMA materialized) + frozen EXP04 VBD-MoE adapter (EMA materialized).
    - Keep VBD-MoE router & experts strictly in eval() mode (zero MoE dropout/noise).
    - Train ONLY 22 decoder PathologyResidualConv2d layers (r=4, alpha=8 -> 269,312 params, gamma=1.0)
      on PVQD tr (1,234) with pure MSE loss and EMA=0.999.
    - Export `path_residual.pt` (~1.04 MB).

  Step 2 (1D Sigmoid DomainGate on Balanced Whole-Utterance h_14):
    - Extract frozen B1 bottleneck features h_14 -> pool(mean+std) (512-dim) once over whole utterances
      (matching inference preprocessing) for balanced VBD tr (1,234 sampled, label=0) + PVQD tr (1,234, label=1),
      validated on full VBD cv (770) + PVQD cv (265).
    - Train 1,537-param DomainGate (LN(512) -> Linear(512, 1) -> Sigmoid) with BCEWithLogitsLoss
      and balanced cv BCE early stopping.
    - Log AUROC, balanced accuracy, duration leakage corr(gamma, duration_s), and SNR-stratified gamma.
    - Export `domain_gate.pt` (~8 KB) + `s3_gated_config.json`.

  Step 3 (Strict FP32 Reload Verification):
    - Disable TF32 strictly during verification and verify on fresh reloaded models:
        (a) gamma=0.0 matches pure frozen VBD-MoE (max|diff| < 1e-6)
        (b) gamma=1.0 matches Step 1 best EMA model (max|diff| < 1e-5)
        (c) gamma=auto matches live unified model (max|y_diff| < 1e-5, max|g_diff| < 1e-6, max|gamma_diff| < 1e-6)

Usage:
    python train_exp05_s3_gated.py --dry_run
    python train_exp05_s3_gated.py \
        --moe_adapter checkpoints/exp04_vbd_moe_soft_e4_r2_lr3e-4/moe_adapter.pt \
        --out_dir checkpoints/exp05_s3_gated_soft_r4
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchaudio
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger
from torch_ema import ExponentialMovingAverage

from sgmse.data_module import SpecsDataModule  # noqa: F401
from sgmse.lora_moe import MoELoRAConv2d, load_moe_adapter_into_model
from sgmse.s3_gated import (
    attach_s3_gated,
    extract_domain_gate_payload,
    extract_path_residual_payload,
    load_domain_gate_into_model,
    load_path_residual_into_model,
    path_delta_norm,
)
from sgmse.util.other import pad_spec
from train_lora_moe import HP_KEYS, MoEDiscriminativeModel

# Disable autograd anomaly detection enabled at import time in sgmse/model.py
torch.autograd.set_detect_anomaly(False)

SR = 16000


class _StopAfterBottleneck(Exception):
    """Internal control-flow signal to short-circuit decoder during h_14 extraction."""


class S3GatedDiscriminativeModel(MoEDiscriminativeModel):
    """
    Unified S3-Gated DiscriminativeModel:
        Frozen B1 + Frozen VBD-MoE (dynamic noise router) + PathologyResidualConv2d (gamma-gated).

    Default `forward(y)` returns `x_hat` (preserving compatibility with Lightning validation_step
    and evaluate_model); pass `return_gates=True` or call `forward_unified(...)` for `(x_hat, g, gamma)`.
    """

    def configure_s3_step1(self, lr_path: float):
        self.lr = float(lr_path)
        self.step1_force_gamma_one = True
        self._last_gate = None
        self._last_logits = None
        self._last_gamma = None
        self._last_domain_logit = None

    def train(self, mode: bool = True, no_ema: bool = False):
        res = super().train(mode, no_ema=no_ema)
        if mode:
            # Keep frozen VBD-MoE router & experts strictly in eval() so VBD-MoE
            # lora_dropout / noisy_gate_std never perturb Step 1 pathology training.
            if hasattr(self, "moe_router") and self.moe_router is not None:
                self.moe_router.eval()
            for mod in self.modules():
                if isinstance(mod, MoELoRAConv2d):
                    mod.eval()
            if hasattr(self, "domain_gate") and self.domain_gate is not None:
                if not any(p.requires_grad for p in self.domain_gate.parameters()):
                    self.domain_gate.eval()
        return res

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters found; call attach_s3_gated() first.")
        return torch.optim.Adam(trainable, lr=self.lr, weight_decay=0.0)

    def forward(
        self,
        y,
        gate_override=None,
        gamma_override=None,
        return_gates: bool = False,
    ):
        if gamma_override is None and getattr(self, "step1_force_gamma_one", False):
            gamma_override = torch.ones((y.size(0), 1), device=y.device, dtype=torch.float32)

        if hasattr(self, "moe_ctx") and self.moe_ctx is not None:
            self.moe_ctx.clear()
            self.moe_ctx.gate_override = gate_override
        if hasattr(self, "domain_ctx") and self.domain_ctx is not None:
            self.domain_ctx.clear()
            self.domain_ctx.gamma_override = gamma_override

        try:
            # Call DiscriminativeModel.forward directly (bypass MoEDiscriminativeModel.forward
            # so moe_ctx and domain_ctx are both captured before clearing).
            x_hat = super(MoEDiscriminativeModel, self).forward(y)
            g = self.moe_ctx.weights if hasattr(self, "moe_ctx") and self.moe_ctx is not None else None
            logits = self.moe_ctx.logits if hasattr(self, "moe_ctx") and self.moe_ctx is not None else None
            gamma = self.domain_ctx.gamma if hasattr(self, "domain_ctx") and self.domain_ctx is not None else None
            d_logit = self.domain_ctx.logit if hasattr(self, "domain_ctx") and self.domain_ctx is not None else None
            self._last_gate = g
            self._last_logits = logits
            self._last_gamma = gamma
            self._last_domain_logit = d_logit
        finally:
            if hasattr(self, "moe_ctx") and self.moe_ctx is not None:
                self.moe_ctx.clear()
            if hasattr(self, "domain_ctx") and self.domain_ctx is not None:
                self.domain_ctx.clear()

        if return_gates:
            return x_hat, g, gamma
        return x_hat

    def forward_unified(self, y, gate_override=None, gamma_override=None):
        return self.forward(
            y,
            gate_override=gate_override,
            gamma_override=gamma_override,
            return_gates=True,
        )

    def training_step(self, batch, batch_idx):
        X, Y = batch
        Xhat = self(Y)
        loss = self._loss(X, Xhat)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            batch_size=self.data_module.batch_size,
        )
        self._last_gate = None
        self._last_logits = None
        self._last_gamma = None
        self._last_domain_logit = None
        return loss

    def validation_step(self, batch, batch_idx):
        loss = super(MoEDiscriminativeModel, self).validation_step(batch, batch_idx)
        self._last_gate = None
        self._last_logits = None
        self._last_gamma = None
        self._last_domain_logit = None
        return loss


class S3Step1EpochCSVLogger(Callback):
    """Logs per-epoch MSE, validation speech metrics, EMA drift, and pathology ||dW||."""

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
        if isinstance(outputs, dict) and "loss" in outputs:
            self._tr_sum += float(outputs["loss"].item())
            self._tr_n += 1
        elif torch.is_tensor(outputs):
            self._tr_sum += float(outputs.item())
            self._tr_n += 1

    def on_validation_epoch_start(self, trainer, pl_module):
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
        tr_loss = self._tr_sum / max(self._tr_n, 1) if self._tr_n > 0 else float("nan")
        ema = pl_module.ema
        dw_norm = path_delta_norm(pl_module)
        row = {
            "epoch": trainer.current_epoch,
            "train_loss": tr_loss,
            "valid_loss": self._pick(m, "valid_loss"),
            "valid_pesq": self._pick(m, "ValidationPESQ"),
            "valid_estoi": self._pick(m, "ValidationESTOI"),
            "valid_sisdr": self._pick(m, "ValidationSISDR"),
            "ema_updates": int(ema.num_updates) if ema.num_updates is not None else 0,
            "ema_max_diff": self._ema_diff,
            "path_delta_norm": dw_norm,
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)
        print(
            f"[step1 epoch {row['epoch']:2d}] tr_mse={tr_loss:.4f} | "
            f"val_mse={row['valid_loss']:.4f} | "
            f"pesq={row['valid_pesq']:.3f} estoi={row['valid_estoi']:.4f} sisdr={row['valid_sisdr']:.2f} | "
            f"ema_diff={self._ema_diff:.2e} ||dW_path||={dw_norm:.3f}"
        )


def parse_batch_limit(value):
    value = str(value)
    return float(value) if "." in value else int(value)


def parse_args():
    ap = argparse.ArgumentParser(description="EXP05: S3-Gated Unified Model (VBD-MoE + Pathology Residual + DomainGate)")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument(
        "--moe_adapter",
        default="checkpoints/exp04_vbd_moe_soft_e4_r2_lr3e-4/moe_adapter.pt",
        help="Path to frozen EXP04 VBD-MoE moe_adapter.pt",
    )
    ap.add_argument("--pvqd_base_dir", default="datasets/pvqd_split/audio")
    ap.add_argument("--vbd_manifest", default="datasets/vbd_manifest.csv")
    ap.add_argument("--pvqd_manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--format", default=None)
    ap.add_argument("--out_dir", default="checkpoints/exp05_s3_gated_soft_r4")
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default=None)

    # Step 1: Pathology Residual LoRA hyperparameters
    ap.add_argument("--path_rank", type=int, default=4)
    ap.add_argument("--path_alpha", type=float, default=8.0)
    ap.add_argument("--path_dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--accumulate_grad_batches", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_eval_files", type=int, default=8)
    ap.add_argument("--limit_train_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--limit_val_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--precision", type=int, default=32)
    ap.add_argument("--gradient_clip_val", type=float, default=1.0)

    # Step 2: DomainGate hyperparameters
    ap.add_argument("--gate_lr", type=float, default=1e-2)
    ap.add_argument("--gate_wd", type=float, default=1e-2)
    ap.add_argument("--gate_batch_size", type=int, default=128)
    ap.add_argument("--gate_epochs", type=int, default=200)
    ap.add_argument("--gate_patience", type=int, default=25)
    ap.add_argument("--vbd_tr_samples", type=int, default=0, help="0 = auto-match len(PVQD tr) = 1234")

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep_raw_ckpt", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args()


def check_splits(base_dir: str) -> Dict[str, int]:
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


def load_manifest_rows(manifest_path: str, split: str) -> List[Dict]:
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["filename"])
    if not rows:
        raise SystemExit(f"No rows with split={split} in {manifest_path}")
    return rows


def stratified_sample_rows(rows: List[Dict], n: int, seed: int) -> List[Dict]:
    """Deterministically sample `n` rows balanced across (noise_type, snr_db) strata."""
    if n >= len(rows):
        return list(rows)
    rng = np.random.RandomState(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r.get("noise_type", ""), r.get("snr_db", ""))].append(r)

    keys = sorted(buckets.keys())
    for k in keys:
        idx = rng.permutation(len(buckets[k]))
        buckets[k] = [buckets[k][i] for i in idx]

    selected: List[Dict] = []
    pos = {k: 0 for k in keys}
    while len(selected) < n:
        progressed = False
        for k in keys:
            if pos[k] < len(buckets[k]):
                selected.append(buckets[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
    selected.sort(key=lambda r: r["filename"])
    return selected


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via rank statistics (Mann-Whitney U), handling ties."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(y_score)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based average rank for ties
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = ranks[sorted_labels == 1].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def snr_bucket_pvqd(snr: float) -> str:
    if snr < 0.0:
        return "<0 dB"
    if snr < 5.0:
        return "0-5 dB"
    if snr < 10.0:
        return "5-10 dB"
    return ">=10 dB"


@torch.no_grad()
def extract_pooled_h14_features(
    model: S3GatedDiscriminativeModel,
    rows: List[Dict],
    device: torch.device,
    desc: str = "",
) -> Tuple[torch.Tensor, List[Dict]]:
    """
    Extract frozen B1 bottleneck pooled features (N, 512) on whole utterances,
    matching exact inference preprocessing (max-abs normalize -> STFT -> spec_fwd -> pad_spec).
    Short-circuits immediately after all_modules[14] to skip the decoder (~2x faster).
    """
    model.eval(no_ema=True)
    captured: Dict[str, torch.Tensor] = {}

    def _capture_hook(_mod, _inp, output):
        captured["feat"] = model.domain_gate.pool(output).squeeze(0).float().cpu()
        raise _StopAfterBottleneck()

    handle = model.dnn.all_modules[14].register_forward_hook(_capture_hook)
    feats: List[torch.Tensor] = []
    meta_rows: List[Dict] = []
    t0 = time.time()
    try:
        for i, r in enumerate(rows, 1):
            noisy_p = Path(r["noisy_path"])
            if not noisy_p.is_file():
                raise SystemExit(f"Missing noisy wav for Step 2: {noisy_p}")
            y, sr = torchaudio.load(str(noisy_p))
            assert sr == SR, f"{noisy_p.name}: sr={sr}, expected {SR}"
            if y.size(0) > 1:
                y = y.mean(0, keepdim=True)
            y = y.float()
            dur_s = y.size(1) / float(SR)

            norm_factor = max(float(y.abs().max().item()), 1e-8)
            Y = torch.unsqueeze(
                model._forward_transform(model._stft((y / norm_factor).to(device))), 0
            )
            Y = pad_spec(Y)

            captured.clear()
            try:
                model(Y)
            except _StopAfterBottleneck:
                pass
            if "feat" not in captured:
                raise RuntimeError(f"Failed to capture h_14 for {noisy_p}")
            feats.append(captured["feat"])
            meta_rows.append(
                {
                    "filename": r["filename"],
                    "speaker_id": r.get("speaker_id", ""),
                    "noise_type": r.get("noise_type", ""),
                    "snr_db": float(r.get("snr_db", "nan")),
                    "duration_s": dur_s,
                }
            )
            if i % 500 == 0 or i == len(rows):
                print(f"[step2 extract {desc}] {i:4d}/{len(rows)} ({time.time() - t0:.1f}s)")
    finally:
        handle.remove()

    return torch.stack(feats, dim=0), meta_rows


def train_domain_gate_step2(
    model: S3GatedDiscriminativeModel,
    args,
    device: torch.device,
) -> Dict:
    """Step 2: Train 1D DomainGate (1,537 params) on balanced whole-utterance h_14 features."""
    t_s2 = time.time()
    pvqd_tr_rows = load_manifest_rows(args.pvqd_manifest, "tr")
    pvqd_cv_rows = load_manifest_rows(args.pvqd_manifest, "cv")
    vbd_tr_all = load_manifest_rows(args.vbd_manifest, "tr")
    vbd_cv_rows = load_manifest_rows(args.vbd_manifest, "cv")

    n_vbd_tr = args.vbd_tr_samples if args.vbd_tr_samples > 0 else len(pvqd_tr_rows)
    if args.dry_run:
        pvqd_tr_rows = pvqd_tr_rows[:20]
        pvqd_cv_rows = pvqd_cv_rows[:12]
        vbd_tr_rows = stratified_sample_rows(vbd_tr_all, 20, seed=args.seed)
        vbd_cv_rows = stratified_sample_rows(vbd_cv_rows, 12, seed=args.seed)
    else:
        vbd_tr_rows = stratified_sample_rows(vbd_tr_all, n_vbd_tr, seed=args.seed)

    print(
        f"\n[step2] extracting whole-utterance frozen B1 h_14 features: "
        f"VBD tr={len(vbd_tr_rows)}, PVQD tr={len(pvqd_tr_rows)}, "
        f"VBD cv={len(vbd_cv_rows)}, PVQD cv={len(pvqd_cv_rows)}"
    )
    f_vbd_tr, _ = extract_pooled_h14_features(model, vbd_tr_rows, device, desc="vbd_tr")
    f_pvqd_tr, _ = extract_pooled_h14_features(model, pvqd_tr_rows, device, desc="pvqd_tr")
    f_vbd_cv, m_vbd_cv = extract_pooled_h14_features(model, vbd_cv_rows, device, desc="vbd_cv")
    f_pvqd_cv, m_pvqd_cv = extract_pooled_h14_features(model, pvqd_cv_rows, device, desc="pvqd_cv")

    x_tr = torch.cat([f_vbd_tr, f_pvqd_tr], dim=0).to(device)
    y_tr = torch.cat(
        [
            torch.zeros(len(f_vbd_tr), 1, dtype=torch.float32),
            torch.ones(len(f_pvqd_tr), 1, dtype=torch.float32),
        ],
        dim=0,
    ).to(device)

    x_vbd_cv = f_vbd_cv.to(device)
    y_vbd_cv = torch.zeros(len(f_vbd_cv), 1, dtype=torch.float32, device=device)
    x_pvqd_cv = f_pvqd_cv.to(device)
    y_pvqd_cv = torch.ones(len(f_pvqd_cv), 1, dtype=torch.float32, device=device)

    # Unfreeze ONLY domain_gate (1,537 params)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.domain_gate.parameters():
        p.requires_grad = True
    model.domain_gate.to(device)

    optimizer = torch.optim.AdamW(
        model.domain_gate.parameters(),
        lr=args.gate_lr,
        weight_decay=args.gate_wd,
    )
    criterion = nn.BCEWithLogitsLoss()

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    n_tr = x_tr.size(0)
    bs = min(args.gate_batch_size, n_tr)
    max_ep = 15 if args.dry_run else args.gate_epochs

    best_bal_bce = float("inf")
    best_epoch = -1
    best_state = None
    no_improve = 0

    for ep in range(max_ep):
        model.domain_gate.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        tr_loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            xb = x_tr[idx]
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            _, logit = model.domain_gate.forward_from_pooled(xb)
            loss = criterion(logit, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        model.domain_gate.eval()
        with torch.no_grad():
            g_vbd, l_vbd = model.domain_gate.forward_from_pooled(x_vbd_cv)
            g_pvqd, l_pvqd = model.domain_gate.forward_from_pooled(x_pvqd_cv)
            bce_vbd = float(criterion(l_vbd, y_vbd_cv).item())
            bce_pvqd = float(criterion(l_pvqd, y_pvqd_cv).item())
            bal_bce = 0.5 * (bce_vbd + bce_pvqd)

        if bal_bce < best_bal_bce - 1e-6:
            best_bal_bce = bal_bce
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.domain_gate.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1

        if ep % 20 == 0 or no_improve == args.gate_patience or ep == max_ep - 1:
            print(
                f"[step2 gate ep {ep:3d}] tr_bce={tr_loss_sum / max(n_batches, 1):.4f} | "
                f"cv_bal_bce={bal_bce:.4f} (vbd={bce_vbd:.4f}, pvqd={bce_pvqd:.4f}) | "
                f"mean_gamma: vbd={float(g_vbd.mean()):.4f}, pvqd={float(g_pvqd.mean()):.4f}"
            )
        if no_improve >= args.gate_patience:
            break

    assert best_state is not None
    model.domain_gate.load_state_dict(best_state, strict=True)
    model.domain_gate.eval()
    for p in model.domain_gate.parameters():
        p.requires_grad = False

    # Comprehensive CV diagnostics on best DomainGate
    with torch.no_grad():
        g_vbd_np = model.domain_gate.forward_from_pooled(x_vbd_cv)[0].squeeze(-1).cpu().numpy()
        g_pvqd_np = model.domain_gate.forward_from_pooled(x_pvqd_cv)[0].squeeze(-1).cpu().numpy()

    y_all = np.concatenate([np.zeros(len(g_vbd_np)), np.ones(len(g_pvqd_np))])
    g_all = np.concatenate([g_vbd_np, g_pvqd_np])
    auroc = compute_auroc(y_all, g_all)
    acc_vbd = float((g_vbd_np < 0.5).mean())
    acc_pvqd = float((g_pvqd_np >= 0.5).mean())
    bal_acc = 0.5 * (acc_vbd + acc_pvqd)

    vbd_dur = np.array([m["duration_s"] for m in m_vbd_cv], dtype=np.float64)
    pvqd_dur = np.array([m["duration_s"] for m in m_pvqd_cv], dtype=np.float64)
    vbd_snr = np.array([m["snr_db"] for m in m_vbd_cv], dtype=np.float64)
    pvqd_snr = np.array([m["snr_db"] for m in m_pvqd_cv], dtype=np.float64)

    # SNR-stratified mean gamma to verify acoustic-domain separation vs SNR shortcut
    vbd_by_snr = defaultdict(list)
    for m, gv in zip(m_vbd_cv, g_vbd_np):
        vbd_by_snr[f"{m['snr_db']:.1f} dB"].append(float(gv))
    pvqd_by_snr = defaultdict(list)
    for m, gv in zip(m_pvqd_cv, g_pvqd_np):
        pvqd_by_snr[snr_bucket_pvqd(m["snr_db"])].append(float(gv))

    gate_metrics = {
        "best_epoch": int(best_epoch),
        "cv_balanced_bce": round(best_bal_bce, 6),
        "cv_auroc": round(auroc, 6),
        "cv_acc_vbd": round(acc_vbd, 4),
        "cv_acc_pvqd": round(acc_pvqd, 4),
        "cv_balanced_acc": round(bal_acc, 4),
        "vbd_cv_gamma": {
            "mean": round(float(g_vbd_np.mean()), 4),
            "std": round(float(g_vbd_np.std()), 4),
            "p05": round(float(np.percentile(g_vbd_np, 5)), 4),
            "p50": round(float(np.percentile(g_vbd_np, 50)), 4),
            "p95": round(float(np.percentile(g_vbd_np, 95)), 4),
        },
        "pvqd_cv_gamma": {
            "mean": round(float(g_pvqd_np.mean()), 4),
            "std": round(float(g_pvqd_np.std()), 4),
            "p05": round(float(np.percentile(g_pvqd_np, 5)), 4),
            "p50": round(float(np.percentile(g_pvqd_np, 50)), 4),
            "p95": round(float(np.percentile(g_pvqd_np, 95)), 4),
        },
        "corr_gamma_duration_vbd_cv": round(safe_pearson(g_vbd_np, vbd_dur), 4),
        "corr_gamma_duration_pvqd_cv": round(safe_pearson(g_pvqd_np, pvqd_dur), 4),
        "corr_gamma_snr_vbd_cv": round(safe_pearson(g_vbd_np, vbd_snr), 4),
        "corr_gamma_snr_pvqd_cv": round(safe_pearson(g_pvqd_np, pvqd_snr), 4),
        "vbd_cv_gamma_by_snr": {
            k: round(float(np.mean(v)), 4)
            for k, v in sorted(vbd_by_snr.items(), key=lambda kv: float(kv[0].split()[0]))
        },
        "pvqd_cv_gamma_by_snr": {
            k: round(float(np.mean(pvqd_by_snr[k])), 4)
            for k in ("<0 dB", "0-5 dB", "5-10 dB", ">=10 dB")
            if k in pvqd_by_snr
        },
        "n_vbd_tr": len(vbd_tr_rows),
        "n_pvqd_tr": len(pvqd_tr_rows),
        "n_vbd_cv": len(vbd_cv_rows),
        "n_pvqd_cv": len(pvqd_cv_rows),
        "step2_wall_time_s": round(time.time() - t_s2, 2),
    }

    print("\n================ Step 2 DomainGate CV Diagnostics ================")
    print(f"  CV AUROC          : {gate_metrics['cv_auroc']:.4f}  (bal_acc={gate_metrics['cv_balanced_acc']:.4f})")
    print(f"  VBD  cv gamma     : mean={gate_metrics['vbd_cv_gamma']['mean']:.4f}  p95={gate_metrics['vbd_cv_gamma']['p95']:.4f}  acc(<0.5)={acc_vbd:.4f}")
    print(f"  PVQD cv gamma     : mean={gate_metrics['pvqd_cv_gamma']['mean']:.4f}  p05={gate_metrics['pvqd_cv_gamma']['p05']:.4f}  acc(>=0.5)={acc_pvqd:.4f}")
    print(f"  corr(gamma, dur)  : VBD={gate_metrics['corr_gamma_duration_vbd_cv']:+.4f}  PVQD={gate_metrics['corr_gamma_duration_pvqd_cv']:+.4f}")
    print(f"  corr(gamma, snr)  : VBD={gate_metrics['corr_gamma_snr_vbd_cv']:+.4f}  PVQD={gate_metrics['corr_gamma_snr_pvqd_cv']:+.4f}")
    print(f"  VBD  gamma by SNR : {gate_metrics['vbd_cv_gamma_by_snr']}")
    print(f"  PVQD gamma by SNR : {gate_metrics['pvqd_cv_gamma_by_snr']}")
    return gate_metrics


def verify_s3_gated_reload_fp32(
    live_model: S3GatedDiscriminativeModel,
    base_ckpt_path: str,
    moe_adapter_path: str,
    path_residual_path: Path,
    domain_gate_path: Path,
    s3_info: Dict,
    device: torch.device,
) -> Dict:
    """
    Strict FP32 (TF32 disabled) reload verification on fresh models:
      1) gamma=0.0  == pure frozen VBD-MoE (max|diff| < 1e-6)
      2) gamma=1.0  == Step 1 live EMA model with gamma=1.0 (max|diff| < 1e-5)
      3) gamma=auto == live unified model (max|y_diff| < 1e-5, max|g_diff| < 1e-6, max|gamma_diff| < 1e-6)
    """
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    pure_moe = None
    reloaded = None
    try:
        live_model.step1_force_gamma_one = False
        live_model.eval(no_ema=True)

        torch.manual_seed(0)
        dummy_y = torch.complex(
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
        )
        g_zero = torch.zeros((1, 1), device=device)
        g_one = torch.ones((1, 1), device=device)

        with torch.no_grad():
            y_live_1, _, _ = live_model.forward_unified(dummy_y, gamma_override=g_one)
            y_live_auto, g_live_auto, gam_live_auto = live_model.forward_unified(dummy_y)
            y_live_1 = y_live_1.detach().cpu()
            y_live_auto = y_live_auto.detach().cpu()
            g_live_auto = g_live_auto.detach().cpu()
            gam_live_auto = gam_live_auto.detach().cpu()

        # 1) Pure frozen VBD-MoE reference
        moe_payload = torch.load(moe_adapter_path, map_location="cpu")
        pure_moe = MoEDiscriminativeModel.load_from_checkpoint(
            base_ckpt_path,
            map_location="cpu",
            base_dir=".",
            batch_size=1,
            num_workers=0,
            num_eval_files=0,
            lr=1e-4,
            strict=True,
        )
        if not pure_moe._error_loading_ema:
            with torch.no_grad():
                pure_moe.ema.copy_to(list(pure_moe.parameters()))
        load_moe_adapter_into_model(pure_moe, moe_payload)
        pure_moe = pure_moe.to(device)
        pure_moe.eval(no_ema=True)

        with torch.no_grad():
            y_pure_moe, g_pure_moe = pure_moe.forward_with_gate(dummy_y)
            y_pure_moe = y_pure_moe.detach().cpu()
            g_pure_moe = g_pure_moe.detach().cpu()

        # 2) Fresh reloaded unified S3-Gated model
        reloaded = S3GatedDiscriminativeModel.load_from_checkpoint(
            base_ckpt_path,
            map_location="cpu",
            base_dir=".",
            batch_size=1,
            num_workers=0,
            num_eval_files=0,
            lr=1e-4,
            strict=True,
        )
        if not reloaded._error_loading_ema:
            with torch.no_grad():
                reloaded.ema.copy_to(list(reloaded.parameters()))
        load_moe_adapter_into_model(reloaded, moe_payload)
        attach_s3_gated(
            reloaded,
            r=s3_info["path_rank"],
            alpha=s3_info["path_alpha"],
            dropout=s3_info["path_dropout"],
            train_domain_gate=False,
        )
        load_path_residual_into_model(reloaded, torch.load(str(path_residual_path), map_location="cpu"))
        load_domain_gate_into_model(reloaded, torch.load(str(domain_gate_path), map_location="cpu"))
        reloaded.step1_force_gamma_one = False
        reloaded = reloaded.to(device)
        reloaded.eval(no_ema=True)

        with torch.no_grad():
            y_rel_0, g_rel_0, _ = reloaded.forward_unified(dummy_y, gamma_override=g_zero)
            y_rel_1, _, _ = reloaded.forward_unified(dummy_y, gamma_override=g_one)
            y_rel_auto, g_rel_auto, gam_rel_auto = reloaded.forward_unified(dummy_y)

        diff_g0_y = float((y_rel_0.cpu() - y_pure_moe).abs().max().item())
        diff_g0_g = float((g_rel_0.cpu() - g_pure_moe).abs().max().item())
        diff_g1_y = float((y_rel_1.cpu() - y_live_1).abs().max().item())
        diff_auto_y = float((y_rel_auto.cpu() - y_live_auto).abs().max().item())
        diff_auto_g = float((g_rel_auto.cpu() - g_live_auto).abs().max().item())
        diff_auto_gam = float((gam_rel_auto.cpu() - gam_live_auto).abs().max().item())

        print(
            f"[verify FP32] gamma=0 vs VBD-MoE: max|y|={diff_g0_y:.3e} max|g|={diff_g0_g:.3e}\n"
            f"[verify FP32] gamma=1 reload    : max|y|={diff_g1_y:.3e}\n"
            f"[verify FP32] gamma=auto reload : max|y|={diff_auto_y:.3e} "
            f"max|g|={diff_auto_g:.3e} max|gamma|={diff_auto_gam:.3e}"
        )
        assert diff_g0_y < 1e-6, f"gamma=0 identity violated: {diff_g0_y:.3e}"
        assert diff_g0_g < 1e-6, f"gamma=0 router mismatch: {diff_g0_g:.3e}"
        assert diff_g1_y < 1e-5, f"gamma=1 reload mismatch: {diff_g1_y:.3e}"
        assert diff_auto_y < 1e-5, f"gamma=auto reload mismatch: {diff_auto_y:.3e}"
        assert diff_auto_g < 1e-6, f"gamma=auto gate mismatch: {diff_auto_g:.3e}"
        assert diff_auto_gam < 1e-6, f"gamma=auto gamma mismatch: {diff_auto_gam:.3e}"
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        del pure_moe, reloaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "verify_gamma0_vs_vbd_moe_max_y": diff_g0_y,
        "verify_gamma0_vs_vbd_moe_max_g": diff_g0_g,
        "verify_gamma1_reload_max_y": diff_g1_y,
        "verify_auto_reload_max_y": diff_auto_y,
        "verify_auto_reload_max_g": diff_auto_g,
        "verify_auto_reload_max_gamma": diff_auto_gam,
    }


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
    log_name = args.log_name or out_dir.name

    counts = check_splits(args.pvqd_base_dir)
    print(f"[data] PVQD tr={counts['tr']}  cv={counts['cv']}  tt={counts['tt']}  ({args.pvqd_base_dir})")

    # 1) Load frozen B1 pretrained checkpoint + materialize B1 EMA
    print(f"[ckpt] base B1    : {args.ckpt}")
    print(f"[ckpt] VBD-MoE    : {args.moe_adapter}")
    load_kwargs = dict(
        map_location="cpu",
        base_dir=args.pvqd_base_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        num_eval_files=args.num_eval_files,
        strict=True,
    )
    if args.format:
        load_kwargs["format"] = args.format
    model = S3GatedDiscriminativeModel.load_from_checkpoint(args.ckpt, **load_kwargs)
    if not getattr(model.dnn, "discriminative", False):
        raise SystemExit("checkpoint is not discriminative (denoiser-only)")

    hp = model.hparams
    print("[hparams] " + "  ".join(f"{k}={hp[k]}" for k in HP_KEYS if k in hp))

    if model._error_loading_ema:
        print("[ema][warn] B1 checkpoint has no EMA state -> using live weights")
    else:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        print("[ema] live parameters <- B1 checkpoint EMA weights")

    # 2) Load frozen EXP04 VBD-MoE adapter (already EMA-smoothed)
    moe_payload = torch.load(args.moe_adapter, map_location="cpu")
    _, _, moe_info = load_moe_adapter_into_model(model, moe_payload)
    print(
        f"[vbd-moe] loaded frozen routing={moe_info['routing']} E={moe_info['num_experts']} "
        f"r={moe_info['rank']} ({moe_info['trainable_params']:,} params)"
    )

    # 3) Freeze B1 + VBD-MoE and attach S3-Gated (PathologyResidualConv2d + DomainGate)
    _, _, s3_info = attach_s3_gated(
        model,
        r=args.path_rank,
        alpha=args.path_alpha,
        dropout=args.path_dropout,
        train_domain_gate=False,
    )
    assert path_delta_norm(model) == 0.0, "Pathology residual delta must be exactly 0 at init!"
    trainable_step1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_step1 == s3_info["path_params"], (
        f"Expected {s3_info['path_params']} trainable Step 1 params, got {trainable_step1}"
    )
    print(
        f"[s3-gated] path_r={s3_info['path_rank']} path_alpha={s3_info['path_alpha']} "
        f"(layers={s3_info['num_path_layers']}, params={s3_info['path_params']:,}) | "
        f"domain_gate={s3_info['domain_gate_params']:,} | "
        f"unified total={s3_info['total_unified_adapter_params']:,} ({s3_info['total_unified_pct']:.3f}%)"
    )

    # 4) Step 1: Train PathologyResidualConv2d on PVQD (with gamma=1.0, EMA=0.999)
    model = model.to(device)
    model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
    model._error_loading_ema = False
    model.configure_s3_step1(lr_path=args.lr)

    for stale in out_dir.glob("best_s3_step1*.ckpt"):
        stale.unlink()

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best_s3_step1",
        monitor="valid_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
        verbose=True,
    )
    curve_cb = S3Step1EpochCSVLogger(out_dir / "training_curves.csv")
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
    step1_wall = time.time() - t0

    best_valid_loss = (
        float(ckpt_cb.best_model_score) if ckpt_cb.best_model_score is not None else None
    )
    if not ckpt_cb.best_model_path:
        raise RuntimeError("No Step 1 checkpoint saved!")

    # Reload best Step 1 checkpoint and materialize EMA weights into live parameters
    best_raw_ckpt = Path(ckpt_cb.best_model_path)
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

    with torch.no_grad():
        model.ema.copy_to(list(model.parameters()))
    model.ema.collected_params = None
    model._error_loading_ema = True
    model = model.to(device)
    model.step1_force_gamma_one = False
    model.eval(no_ema=True)

    final_path_dw = path_delta_norm(model)
    path_payload = extract_path_residual_payload(
        model=model,
        config=s3_info,
        base_ckpt=args.ckpt,
        moe_adapter_path=args.moe_adapter,
        metrics={
            "best_valid_loss": best_valid_loss,
            "epoch": raw_best.get("epoch"),
            "global_step": raw_best.get("global_step"),
            "final_path_delta_norm": final_path_dw,
        },
    )
    path_residual_path = out_dir / "path_residual.pt"
    torch.save(path_payload, str(path_residual_path))
    path_mb = path_residual_path.stat().st_size / (1024 * 1024)
    print(f"[export] saved path_residual.pt -> {path_residual_path} ({path_mb:.2f} MB, ||dW||={final_path_dw:.3f})")

    if not args.keep_raw_ckpt and best_raw_ckpt.is_file():
        os.remove(best_raw_ckpt)
        print(f"[export] removed temporary raw checkpoint {best_raw_ckpt}")

    # 5) Step 2: Train 1D DomainGate on balanced whole-utterance h_14 features
    gate_metrics = train_domain_gate_step2(model, args, device)
    gate_payload = extract_domain_gate_payload(model.domain_gate, metrics=gate_metrics)
    domain_gate_path = out_dir / "domain_gate.pt"
    torch.save(gate_payload, str(domain_gate_path))
    gate_kb = domain_gate_path.stat().st_size / 1024.0
    print(f"[export] saved domain_gate.pt -> {domain_gate_path} ({gate_kb:.1f} KB)")

    # Save unified manifest config
    unified_cfg = {
        "base_ckpt": args.ckpt,
        "moe_adapter": args.moe_adapter,
        "path_residual": str(path_residual_path),
        "domain_gate": str(domain_gate_path),
        "vbd_moe": moe_info,
        "s3_gated": s3_info,
    }
    (out_dir / "s3_gated_config.json").write_text(
        json.dumps(unified_cfg, indent=2), encoding="utf-8"
    )

    # 6) Step 3: Strict FP32 Reload Verification
    verify_info = verify_s3_gated_reload_fp32(
        live_model=model,
        base_ckpt_path=args.ckpt,
        moe_adapter_path=args.moe_adapter,
        path_residual_path=path_residual_path,
        domain_gate_path=domain_gate_path,
        s3_info=s3_info,
        device=device,
    )

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    meta = {
        "args": vars(args),
        "pvqd_split_sizes": counts,
        "hparams": {k: str(hp[k]) for k in HP_KEYS if k in hp},
        "vbd_moe": moe_info,
        "s3_gated": s3_info,
        "step1": {
            "best_valid_loss": best_valid_loss,
            "epochs_done": trainer.current_epoch + 1,
            "wall_time_s": round(step1_wall, 2),
            "final_path_delta_norm": round(final_path_dw, 6),
            "path_residual_mb": round(path_mb, 3),
        },
        "step2_domain_gate": gate_metrics,
        "verify_fp32": verify_info,
        "peak_vram_gb": round(peak_vram_gb, 3),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[done] Step1={step1_wall / 60:.1f} min (ep={meta['step1']['epochs_done']}, "
        f"best_val={best_valid_loss:.4f}) | Step2={gate_metrics['step2_wall_time_s']:.1f}s "
        f"(AUROC={gate_metrics['cv_auroc']:.4f}) | peak_vram={peak_vram_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
