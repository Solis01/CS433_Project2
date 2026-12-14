"""
EXP 08 - Data Augmentation for Pathological Speech Enhancement (arXiv:2602.14671).

Unified 4-card experimental driver supporting:
  - Card 1 (`da1_noise`)         : EXP03 all_r4 (LoRA, MSE) + Dynamic CHiME-3 tr Noise Aug
  - Card 2 (`da2_specmix`)       : EXP03 all_r4 (LoRA, MSE) + Pure SpecMix (static pairs)
  - Card 3 (`da3_combined`)      : EXP03 all_r4 (LoRA, MSE) + Noise Aug + Gentle TimeStretch + SpecMix
  - Card 4 (`da4_film_combined`) : EXP07-C (LoRA + WavLM-FiLM enroll + Composite Loss)
                                   + Noise Aug + Gentle TimeStretch + SpecMix

Strict zero-leakage guarantees:
  - CHiME-3 background noise uses ONLY the 9 tr-exclusive CH5 sessions from
    `datasets/libri_chime3/build_stats.json` (zero overlap with cv/tt).
  - SpecMix pairs ONLY PVQD tr utterances and applies the EXACT same binary mask M to
    both clean X and noisy Y. In `voice_film` mode, SpecMix-blended samples automatically
    zero out `cond_mask=0` (preventing speaker-label conflict) and derive their composite
    SI-SDR waveform target directly from `safe_spec_back(X_mix)` via iSTFT.
  - Validation (`cv`) is 100% deterministic with ZERO data augmentation.

Exports:
  - `--arch lora`: merged standard `best.ckpt` (verified FP32 <1e-4, drop-in for
    `scripts/exp01_enhance.py`) + lightweight `lora_adapter.pt`.
  - `--arch voice_film`: lightweight `voice_film_adapter.pt` (verified FP32 0.000e+00,
    drop-in for `scripts/exp07_enhance_film.py`).
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchaudio
from pytorch_lightning.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset
from torch_ema import ExponentialMovingAverage

from sgmse.data_aug import (
    SR,
    apply_specmix_pair,
    load_tr_chime3_noises,
    mix_clean_with_noise,
    time_stretch_waveform,
)
from sgmse.data_module import SpecsDataModule  # noqa: F401
from sgmse.lora import inject_lora, lora_delta_norm
from sgmse.model import DiscriminativeModel
from sgmse.voice_film import (
    attach_voice_film,
    extract_exp07_adapter_payload,
    film_weight_norm,
)
from train_exp07_voice_film import (
    safe_si_sdr_torch,
    safe_spec_back,
    verify_fp32_reload,
)
from train_lora import export_and_verify_merged_checkpoint

torch.autograd.set_detect_anomaly(False)


class PVQDDADataset(Dataset):
    """
    STORM-compatible PVQD dataset with composable arXiv:2602.14671 Data Augmentation:
      - Dynamic tr-exclusive CHiME-3 noise augmentation (`noise_aug_prob`)
      - Gentle pitch-preserving time stretching (`time_stretch_prob`, `rate in [ts_min, ts_max]`)
      - Exact binary TF SpecMix (`specmix_prob`)
      - Optional WavLM-Base L1..6 clinical enrollment conditioning (`use_film=True`)
    """

    def __init__(
        self,
        manifest_path: str,
        split: str,
        stft_kwargs: Dict,
        spec_transform,
        num_frames: int = 256,
        noise_aug_prob: float = 0.0,
        noise_pool: Optional[List[np.ndarray]] = None,
        snr_min: float = -6.0,
        snr_max: float = 14.0,
        time_stretch_prob: float = 0.0,
        ts_min: float = 0.90,
        ts_max: float = 1.10,
        specmix_prob: float = 0.0,
        use_film: bool = False,
        wavlm_cache: Optional[Dict] = None,
        cond_drop_prob: float = 0.05,
    ):
        self.split = split
        self.is_train = split == "tr"
        self.stft_kwargs = stft_kwargs
        self.hop_length = int(stft_kwargs["hop_length"])
        self.num_frames = int(num_frames)
        self.spec_transform = spec_transform

        self.noise_aug_prob = float(noise_aug_prob) if self.is_train else 0.0
        self.noise_pool = noise_pool
        self.snr_min = float(snr_min)
        self.snr_max = float(snr_max)
        self.time_stretch_prob = float(time_stretch_prob) if self.is_train else 0.0
        self.ts_min = float(ts_min)
        self.ts_max = float(ts_max)
        self.specmix_prob = float(specmix_prob) if self.is_train else 0.0

        self.use_film = bool(use_film)
        self.cond_drop_prob = float(cond_drop_prob) if self.is_train else 0.0

        with open(manifest_path, newline="", encoding="utf-8") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.rows.sort(key=lambda r: r["filename"])
        if not self.rows:
            raise SystemExit(f"No rows with split={split} in {manifest_path}")

        self.clean_cache: Dict[str, torch.Tensor] = {}
        self.num_layers = 6
        self.feat_dim = 1536
        self.by_spk: Dict[str, List[str]] = defaultdict(list)

        if self.use_film:
            assert wavlm_cache is not None, "use_film=True requires wavlm_cache"
            self.clean_cache = wavlm_cache["clean"]
            self.num_layers = int(wavlm_cache["num_layers"])
            self.feat_dim = int(wavlm_cache["feat_dim"])
            for r in self.rows:
                self.by_spk[r["speaker_id"]].append(r["filename"])
            for spk in self.by_spk:
                self.by_spk[spk].sort()

    def __len__(self) -> int:
        return len(self.rows)

    def _pick_enrollment_feat(self, filename: str, speaker_id: str) -> tuple:
        peers = [fn for fn in self.by_spk[speaker_id] if fn != filename]
        if not peers or (self.cond_drop_prob > 0.0 and np.random.rand() < self.cond_drop_prob):
            return torch.zeros((self.num_layers, self.feat_dim), dtype=torch.float32), 0.0
        if self.is_train:
            ref_fn = peers[int(np.random.randint(0, len(peers)))]
        else:
            all_spk = self.by_spk[speaker_id]
            k = all_spk.index(filename)
            ref_fn = all_spk[(k + 1) % len(all_spk)]
            assert ref_fn != filename
        return self.clean_cache[ref_fn].float(), 1.0

    def _load_single_sample(self, idx: int, need_ssl: bool) -> tuple:
        r = self.rows[idx]
        fn = r["filename"]
        spk = r["speaker_id"]

        x, sr_x = torchaudio.load(r["clean_path"])
        assert sr_x == SR
        if x.size(0) > 1:
            x = x[:1]
        x = x.float()

        did_stretch = False
        rate = 1.0
        if self.time_stretch_prob > 0.0 and np.random.rand() < self.time_stretch_prob:
            rate = float(np.random.uniform(self.ts_min, self.ts_max))
            x = time_stretch_waveform(x, rate=rate)
            did_stretch = True

        # If clean speech was stretched and we have a real noise pool, ALWAYS mix real
        # unstretched CHiME-3 noise so background noise is never artificially phase-vocoded.
        do_dyn_noise = (
            self.noise_pool is not None
            and (did_stretch or (self.noise_aug_prob > 0.0 and np.random.rand() < self.noise_aug_prob))
        )
        if do_dyn_noise:
            x_np, y_np = mix_clean_with_noise(
                x.squeeze(0).numpy().copy(),
                self.noise_pool,
                snr_min=self.snr_min,
                snr_max=self.snr_max,
            )
            x = torch.from_numpy(x_np).unsqueeze(0)
            y = torch.from_numpy(y_np).unsqueeze(0)
        else:
            y, sr_y = torchaudio.load(r["noisy_path"])
            assert sr_y == SR
            if y.size(0) > 1:
                y = y[:1]
            y = y.float()
            if did_stretch:
                # Fallback if someone uses time_stretch without a noise pool
                y = time_stretch_waveform(y, rate=rate)

        min_len = min(x.size(-1), y.size(-1))
        x, y = x[..., :min_len], y[..., :min_len]

        normfac = max(float(y.abs().max().item()), 1e-8)

        target_len = (self.num_frames - 1) * self.hop_length
        current_len = x.size(-1)
        pad = max(target_len - current_len, 0)
        if pad == 0:
            if self.is_train:
                start = int(np.random.uniform(0, current_len - target_len))
            else:
                start = int((current_len - target_len) / 2)
            x = x[..., start : start + target_len]
            y = y[..., start : start + target_len]
        else:
            x = F.pad(x, (pad // 2, pad // 2 + (pad % 2)), mode="constant")
            y = F.pad(y, (pad // 2, pad // 2 + (pad % 2)), mode="constant")

        x = x / normfac
        y = y / normfac

        X = self.spec_transform(torch.stft(x, **self.stft_kwargs))
        Y = self.spec_transform(torch.stft(y, **self.stft_kwargs))

        if need_ssl and self.use_film:
            ssl_feat, mask_val = self._pick_enrollment_feat(fn, spk)
        else:
            ssl_feat = torch.zeros((1,), dtype=torch.float32)
            mask_val = 0.0

        return X, Y, x.squeeze(0), ssl_feat, mask_val

    def __getitem__(self, i: int):
        do_specmix = self.specmix_prob > 0.0 and len(self.rows) >= 2 and (np.random.rand() < self.specmix_prob)

        # If SpecMix will blend two speakers, skip enrollment fetch and zero cond_mask cleanly
        X1, Y1, x1_time, ssl_feat, mask_val = self._load_single_sample(i, need_ssl=(not do_specmix))

        if do_specmix:
            j = int(np.random.randint(0, len(self.rows) - 1))
            if j >= i:
                j += 1
            X2, Y2, _, _, _ = self._load_single_sample(j, need_ssl=False)
            X, Y, _ = apply_specmix_pair(X1, Y1, X2, Y2)
            is_specmix = 1
            if self.use_film:
                ssl_feat = torch.zeros((self.num_layers, self.feat_dim), dtype=torch.float32)
                mask_val = 0.0
        else:
            X, Y = X1, Y1
            is_specmix = 0

        return (
            X,
            Y,
            x1_time,
            ssl_feat,
            torch.tensor([mask_val], dtype=torch.float32),
            torch.tensor([is_specmix], dtype=torch.int64),
        )


class DADiscriminativeModel(DiscriminativeModel):
    """
    DiscriminativeModel subclass supporting both:
      - Pure LoRA (arch='lora', identical to EXP03 all_r4 with drop-in merged ckpt export)
      - LoRA + WavLM-FiLM (arch='voice_film', identical to EXP07-C with voice_film_adapter export)
    """

    def configure_exp08(
        self,
        lr: float,
        use_film: bool = False,
        loss_mode: str = "mse",
        lambda_sisdr: float = 0.5,
        lambda_mag: float = 0.05,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
    ):
        self.lr = float(lr)
        self.use_film = bool(use_film)
        self.loss_mode = loss_mode
        self.lambda_sisdr = float(lambda_sisdr)
        self.lambda_mag = float(lambda_mag)
        self._exp08_train_loader = train_loader
        self._exp08_val_loader = val_loader
        self._val_sisdrs: List[float] = []

    def train_dataloader(self):
        return self._exp08_train_loader

    def val_dataloader(self):
        return self._exp08_val_loader

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters found; attach LoRA/FiLM first.")
        return torch.optim.Adam(trainable, lr=self.lr, weight_decay=0.0)

    def forward(self, y, ssl_stats=None, cond_mask=None):
        has_ctx = hasattr(self, "voice_ctx") and self.voice_ctx is not None
        if has_ctx:
            self.voice_ctx.clear()
            if ssl_stats is not None:
                self.voice_ctx.z_voice = self.voice_projector(ssl_stats, cond_mask=cond_mask)
        try:
            x_hat = super().forward(y)
        finally:
            if has_ctx:
                self.voice_ctx.clear()
        return x_hat

    def _spec_to_time_diff(self, X_spec: torch.Tensor, target_len: int) -> torch.Tensor:
        s_uncomp = safe_spec_back(
            X_spec.squeeze(1),
            spec_factor=self.data_module.spec_factor,
            spec_abs_exponent=self.data_module.spec_abs_exponent,
        )
        return self._istft(s_uncomp, length=target_len)

    def _compute_losses(self, X, Xhat, x_time, is_specmix, compute_sisdr: bool):
        mse = self._loss(X, Xhat)

        if self.loss_mode == "mse":
            if compute_sisdr:
                with torch.no_grad():
                    xhat_time = self._spec_to_time_diff(Xhat.detach(), x_time.size(-1))
                    sisdrs = torch.stack([safe_si_sdr_torch(x_time[i], xhat_time[i]) for i in range(X.size(0))])
                    sisdr_val = sisdrs.mean()
            else:
                sisdr_val = torch.tensor(0.0, device=X.device)
            return mse, mse.detach(), sisdr_val.detach()

        # Composite loss (EXP07-C / DA-4): keep time-domain target 100% aligned for SpecMix items
        target_len = x_time.size(-1)
        x_ref = x_time
        if bool((is_specmix > 0).any().item()):
            with torch.no_grad():
                x_from_spec = self._spec_to_time_diff(X.detach(), target_len)
            sel = (is_specmix > 0).to(x_time.device)  # (B, 1)
            x_ref = torch.where(sel, x_from_spec, x_time)

        xhat_time = self._spec_to_time_diff(Xhat, target_len)
        sisdrs = torch.stack([safe_si_sdr_torch(x_ref[i], xhat_time[i]) for i in range(X.size(0))])
        sisdr_mean = sisdrs.mean()

        mag_x = torch.sqrt(X.real.pow(2) + X.imag.pow(2) + 1e-12)
        mag_xh = torch.sqrt(Xhat.real.pow(2) + Xhat.imag.pow(2) + 1e-12)
        mag_l1 = torch.mean(torch.sum((mag_xh - mag_x).abs().reshape(X.size(0), -1), dim=-1))
        total = mse + self.lambda_mag * mag_l1 - self.lambda_sisdr * sisdr_mean
        return total, mse.detach(), sisdr_mean.detach()

    def training_step(self, batch, batch_idx):
        X, Y, x_time, ssl_feat, cond_mask, is_specmix = batch
        if self.use_film:
            Xhat = self(Y, ssl_stats=ssl_feat, cond_mask=cond_mask)
        else:
            Xhat = self(Y)
        total, mse, sisdr = self._compute_losses(X, Xhat, x_time, is_specmix, compute_sisdr=False)
        bs = X.size(0)
        self.log("train_loss", total, on_step=True, on_epoch=True, batch_size=bs)
        self.log("train_mse", mse, on_step=False, on_epoch=True, batch_size=bs)
        return {"loss": total, "mse": mse, "sisdr": sisdr}

    def validation_step(self, batch, batch_idx):
        X, Y, x_time, ssl_feat, cond_mask, is_specmix = batch
        if self.use_film:
            Xhat = self(Y, ssl_stats=ssl_feat, cond_mask=cond_mask)
        else:
            Xhat = self(Y)
        total, mse, sisdr = self._compute_losses(X, Xhat, x_time, is_specmix, compute_sisdr=True)
        bs = X.size(0)
        self.log("valid_loss", total, on_step=False, on_epoch=True, batch_size=bs)
        self.log("valid_mse", mse, on_step=False, on_epoch=True, batch_size=bs)
        self.log("valid_sisdr", sisdr, on_step=False, on_epoch=True, batch_size=bs)
        self._val_sisdrs.append(float(sisdr.item()))
        return total


class Exp08EpochCSVLogger(Callback):
    def __init__(self, path: Path, use_film: bool):
        super().__init__()
        self.path = Path(path)
        self.use_film = bool(use_film)
        self.rows = []
        self._tr_loss_sum = 0.0
        self._tr_mse_sum = 0.0
        self._tr_n = 0

    @staticmethod
    def _pick(m, k):
        return float(m[k]) if k in m else float("nan")

    def on_train_epoch_start(self, trainer, pl_module):
        self._tr_loss_sum = 0.0
        self._tr_mse_sum = 0.0
        self._tr_n = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if isinstance(outputs, dict) and "loss" in outputs:
            self._tr_loss_sum += float(outputs["loss"].detach().item())
            self._tr_mse_sum += float(outputs["mse"].detach().item())
            self._tr_n += 1

    def on_validation_epoch_start(self, trainer, pl_module):
        pl_module._val_sisdrs = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        n = max(self._tr_n, 1)
        tr_loss = self._tr_loss_sum / n if self._tr_n > 0 else float("nan")
        tr_mse = self._tr_mse_sum / n if self._tr_n > 0 else float("nan")
        val_loss = self._pick(m, "valid_loss")
        val_mse = self._pick(m, "valid_mse")
        val_sisdr = float(np.mean(pl_module._val_sisdrs)) if pl_module._val_sisdrs else float("nan")
        lw = (
            [round(float(x), 3) for x in pl_module.voice_projector.layer_weights().detach().cpu().tolist()]
            if self.use_film
            else []
        )
        row = {
            "epoch": trainer.current_epoch,
            "train_loss": tr_loss,
            "train_mse": tr_mse,
            "valid_loss": val_loss,
            "valid_mse": val_mse,
            "valid_sisdr_crop": val_sisdr,
            "lora_delta_norm": lora_delta_norm(pl_module),
            "film_weight_norm": film_weight_norm(pl_module) if self.use_film else 0.0,
            "wavlm_layer_weights": json.dumps(lw),
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)
        extra = f" ||W_film||={row['film_weight_norm']:.3f} lw={lw}" if self.use_film else ""
        print(
            f"[epoch {row['epoch']:2d}] tr_mse={tr_mse:.3f} | val_loss={val_loss:.3f} val_mse={val_mse:.3f} "
            f"val_sisdr={val_sisdr:.2f} | ||dW_lora||={row['lora_delta_norm']:.3f}{extra}"
        )


def parse_batch_limit(v):
    s = str(v)
    return float(s) if "." in s else int(s)


def parse_args():
    ap = argparse.ArgumentParser(description="EXP08: Data Augmentation for Pathological SE (arXiv:2602.14671)")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--wavlm_cache", default="datasets/pvqd_wavlm_l1to6_cache.pt")
    ap.add_argument("--build_stats_json", default="datasets/libri_chime3/build_stats.json")
    ap.add_argument("--chime_bg_dir", default="datasets/chime3_noise_raw/CHiME3/data/audio/16kHz/backgrounds")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default=None)

    # Architecture
    ap.add_argument("--arch", default="lora", choices=("lora", "voice_film"))
    ap.add_argument("--lora_target", default="all_resblocks")
    ap.add_argument("--lora_rank", type=int, default=4)
    ap.add_argument("--lora_alpha", type=float, default=8.0)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--film_target", default="all_resblocks")
    ap.add_argument("--z_dim", type=int, default=32)
    ap.add_argument("--proj_dropout", type=float, default=0.1)
    ap.add_argument("--cond_drop_prob", type=float, default=0.05)

    # Data Augmentation knobs (arXiv:2602.14671)
    ap.add_argument("--noise_aug_prob", type=float, default=0.0)
    ap.add_argument("--snr_min", type=float, default=-6.0)
    ap.add_argument("--snr_max", type=float, default=14.0)
    ap.add_argument("--time_stretch_prob", type=float, default=0.0)
    ap.add_argument("--ts_min", type=float, default=0.90)
    ap.add_argument("--ts_max", type=float, default=1.10)
    ap.add_argument("--specmix_prob", type=float, default=0.0)

    # Loss & optimization (exact match to EXP03 all_r4 & EXP07-C)
    ap.add_argument("--loss_mode", default="mse", choices=("mse", "composite"))
    ap.add_argument("--lambda_sisdr", type=float, default=0.5)
    ap.add_argument("--lambda_mag", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--limit_train_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--limit_val_batches", type=parse_batch_limit, default=1.0)
    ap.add_argument("--gradient_clip_val", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep_raw_ckpt", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    if not torch.cuda.is_available():
        raise SystemExit("no GPU visible - check --gres=gpu:1")
    device = torch.device("cuda")

    if args.dry_run:
        args.max_epochs = 1
        args.limit_train_batches = 2
        args.limit_val_batches = 2
        args.num_workers = 0
        args.out_dir += "_dryrun"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_name = args.log_name or out_dir.name
    use_film = args.arch == "voice_film"

    # 1) Load frozen B1 pretrained checkpoint + materialize B1 EMA weights
    model = DADiscriminativeModel.load_from_checkpoint(
        args.ckpt,
        map_location="cpu",
        base_dir="datasets/pvqd_split/audio",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        num_eval_files=0,
        strict=True,
    )
    if not model._error_loading_ema:
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        print("[ema] live parameters <- B1 checkpoint EMA weights")

    # 2) Attach LoRA (or LoRA + Zero-Init WavLM-FiLM)
    if use_film:
        _, _, arch_info = attach_voice_film(
            model,
            lora_target=args.lora_target,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            film_target=args.film_target,
            num_ssl_layers=6,
            ssl_in_dim=1536,
            z_dim=args.z_dim,
            proj_dropout=args.proj_dropout,
        )
        assert lora_delta_norm(model) == 0.0 and film_weight_norm(model) == 0.0
    else:
        arch_info = inject_lora(
            model,
            preset=args.lora_target,
            r=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        assert lora_delta_norm(model) == 0.0

    print(
        f"[exp08] arch={args.arch} loss={args.loss_mode} | "
        f"DA(noise={args.noise_aug_prob}, ts={args.time_stretch_prob}[{args.ts_min},{args.ts_max}], "
        f"specmix={args.specmix_prob}) | "
        f"trainable={arch_info.get('total_trainable_params', arch_info.get('trainable_params')):,}"
    )

    # 3) Datasets & loaders
    noise_pool = (
        load_tr_chime3_noises(args.build_stats_json, args.chime_bg_dir)
        if (args.noise_aug_prob > 0.0 or args.time_stretch_prob > 0.0)
        else None
    )
    wavlm_cache = torch.load(args.wavlm_cache, map_location="cpu") if use_film else None

    dm = model.data_module
    tr_ds = PVQDDADataset(
        manifest_path=args.manifest,
        split="tr",
        stft_kwargs=dm.stft_kwargs,
        spec_transform=dm.spec_fwd,
        num_frames=dm.num_frames,
        noise_aug_prob=args.noise_aug_prob,
        noise_pool=noise_pool,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        time_stretch_prob=args.time_stretch_prob,
        ts_min=args.ts_min,
        ts_max=args.ts_max,
        specmix_prob=args.specmix_prob,
        use_film=use_film,
        wavlm_cache=wavlm_cache,
        cond_drop_prob=args.cond_drop_prob,
    )
    cv_ds = PVQDDADataset(
        manifest_path=args.manifest,
        split="cv",
        stft_kwargs=dm.stft_kwargs,
        spec_transform=dm.spec_fwd,
        num_frames=dm.num_frames,
        use_film=use_film,
        wavlm_cache=wavlm_cache,
        cond_drop_prob=0.0,
    )
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    cv_loader = DataLoader(cv_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"[data] PVQD tr={len(tr_ds)}  cv={len(cv_ds)}")

    # 4) Move to GPU, rebuild EMA, configure trainer
    model = model.to(device)
    model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
    model._error_loading_ema = False
    model.configure_exp08(
        lr=args.lr,
        use_film=use_film,
        loss_mode=args.loss_mode,
        lambda_sisdr=args.lambda_sisdr,
        lambda_mag=args.lambda_mag,
        train_loader=tr_loader,
        val_loader=cv_loader,
    )

    for stale in out_dir.glob("best_exp08*.ckpt"):
        stale.unlink()

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best_exp08",
        monitor="valid_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
        verbose=True,
    )
    curve_cb = Exp08EpochCSVLogger(out_dir / "training_curves.csv", use_film=use_film)
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.max_epochs,
        precision=32,
        logger=TensorBoardLogger(save_dir=args.log_dir, name=log_name),
        callbacks=[
            ckpt_cb,
            EarlyStopping(monitor="valid_loss", mode="min", patience=args.patience),
            TQDMProgressBar(refresh_rate=20),
            curve_cb,
        ],
        log_every_n_steps=20,
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        gradient_clip_val=args.gradient_clip_val,
        default_root_dir=str(out_dir),
    )

    t0 = time.time()
    trainer.fit(model)
    wall = time.time() - t0

    best_raw = Path(ckpt_cb.best_model_path)
    best_val = float(ckpt_cb.best_model_score)

    if use_film:
        raw = torch.load(str(best_raw), map_location="cpu")
        model.ema.collected_params = None
        model.train(True, no_ema=True)
        model = model.to("cpu")
        model.load_state_dict(raw["state_dict"], strict=True)
        model.ema.load_state_dict(raw["ema"])
        with torch.no_grad():
            model.ema.copy_to(list(model.parameters()))
        model.ema.collected_params = None
        model._error_loading_ema = True
        model = model.to(device)
        model.eval(no_ema=True)

        arch_info["cond_mode"] = "enroll"
        arch_info["loss_mode"] = args.loss_mode
        arch_info["da"] = {
            "noise_aug_prob": args.noise_aug_prob,
            "time_stretch_prob": args.time_stretch_prob,
            "specmix_prob": args.specmix_prob,
        }
        payload = extract_exp07_adapter_payload(
            model=model,
            config=arch_info,
            base_ckpt=args.ckpt,
            metrics={
                "best_valid_loss": best_val,
                "epoch": raw.get("epoch"),
                "global_step": raw.get("global_step"),
                "lora_delta_norm": lora_delta_norm(model),
                "film_weight_norm": film_weight_norm(model),
                "wavlm_layer_weights": [
                    round(float(x), 4) for x in model.voice_projector.layer_weights().detach().cpu().tolist()
                ],
            },
        )
        adapter_path = out_dir / "voice_film_adapter.pt"
        torch.save(payload, str(adapter_path))
        (out_dir / "voice_film_config.json").write_text(json.dumps(arch_info, indent=2), encoding="utf-8")
        if not args.keep_raw_ckpt and best_raw.is_file():
            os.remove(best_raw)
        export_info = verify_fp32_reload(model, args.ckpt, adapter_path, device)
    else:
        export_info = export_and_verify_merged_checkpoint(
            model=model,
            best_lora_ckpt_path=best_raw,
            out_dir=out_dir,
            lora_info=arch_info,
            base_ckpt_path=args.ckpt,
            best_valid_loss=best_val,
            device=device,
            lr=args.lr,
            keep_unmerged=args.keep_raw_ckpt,
        )

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    meta = {
        "args": vars(args),
        "arch_info": arch_info,
        "best_valid_loss": best_val,
        "epochs_done": trainer.current_epoch + 1,
        "wall_time_s": round(wall, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "export_info": export_info,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {wall / 60:.1f} min, best_val={best_val:.4f}, peak_vram={peak_vram:.2f} GB")


if __name__ == "__main__":
    main()
