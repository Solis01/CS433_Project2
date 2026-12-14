"""
EXP 07 - Voice-Conditioned PEFT (LoRA all_resblocks + Zero-Init WavLM-FiLM) Training on PVQD.

Supports three strictly controlled experimental arms:
  - EXP07-A (`--cond_mode blind --loss_mode mse`):
      Blind noisy WavLM (L1..6) FiLM + LoRA all_resblocks r=4 on static 1,234 PVQD pairs.
  - EXP07-B (`--cond_mode enroll --loss_mode mse`):
      Clinical 2-3s same-speaker different-sentence clean enrollment WavLM (L1..6) FiLM
      + LoRA all_resblocks r=4 on static 1,234 PVQD pairs (with 15% condition dropout).
  - EXP07-C (`--cond_mode enroll --use_dynamic_mix --loss_mode composite`):
      Adds arXiv:2602.14671 on-the-fly CHiME-3 tr-session noise remixing (zero cv/tt
      noise leakage!) + compressed magnitude & SI-SDR composite loss.

Exports lightweight `voice_film_adapter.pt` (~3.0 MB) + `voice_film_config.json`,
verifies strict FP32 reload equivalence (allow_tf32=False) on BOTH active and zero conditioning.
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
import soundfile as sf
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

from sgmse.data_module import SpecsDataModule  # noqa: F401
from sgmse.lora import lora_delta_norm
from sgmse.model import DiscriminativeModel
from sgmse.util.other import si_sdr_torch
from sgmse.voice_film import (
    attach_voice_film,
    extract_exp07_adapter_payload,
    film_weight_norm,
    load_exp07_adapter_into_model,
)
from scripts.exp07_extract_wavlm_cache import extract_wavlm_layers_pooled, load_wavlm_base

torch.autograd.set_detect_anomaly(False)

SR = 16000
HP_KEYS = [
    "backbone", "sde", "n_fft", "hop_length", "num_frames", "window",
    "spec_factor", "spec_abs_exponent", "spatial_channels",
    "loss_type", "lr", "ema_decay", "t_eps", "num_eval_files",
]


def safe_si_sdr_torch(s: torch.Tensor, s_hat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Gradient-safe SI-SDR (avoids 0-norm division & sqrt-at-0 NaN on silent crops)."""
    min_len = min(s.size(-1), s_hat.size(-1))
    s = s[..., :min_len]
    s_hat = s_hat[..., :min_len]
    s_energy = torch.sum(s * s) + eps
    alpha = torch.sum(s_hat * s) / s_energy
    target = alpha * s
    noise = s_hat - target
    return 10.0 * torch.log10((torch.sum(target * target) + eps) / (torch.sum(noise * noise) + eps))


def safe_spec_back(spec: torch.Tensor, spec_factor: float = 0.15, spec_abs_exponent: float = 0.5) -> torch.Tensor:
    """Differentiable inverse spectral compression without atan2/angle NaN gradients at 0."""
    s = spec / spec_factor
    if abs(spec_abs_exponent - 1.0) < 1e-6:
        return s
    mag = torch.sqrt(s.real.pow(2) + s.imag.pow(2) + 1e-12)
    scale = mag.pow((1.0 / spec_abs_exponent) - 1.0)
    return torch.complex(s.real * scale, s.imag * scale)


def load_tr_chime3_noises(build_stats_json: str, chime_bg_dir: str) -> List[np.ndarray]:
    """Load ONLY the tr-exclusive CHiME-3 CH5 background sessions (zero cv/tt noise leakage)."""
    stats = json.loads(Path(build_stats_json).read_text(encoding="utf-8"))
    tr_sessions = stats["noise_sessions"]["tr"]
    bg_dir = Path(chime_bg_dir)
    noises: List[np.ndarray] = []
    loaded_names = []
    for nt in sorted(tr_sessions.keys()):
        for fname in sorted(tr_sessions[nt]):
            p = bg_dir / fname
            if not p.is_file():
                raise SystemExit(f"Missing tr CHiME-3 noise session: {p}")
            arr, sr = sf.read(str(p), dtype="float32")
            assert sr == SR, f"{fname}: sr={sr} != {SR}"
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            noises.append(arr)
            loaded_names.append(fname)
    print(f"[dynamic-mix] Loaded {len(noises)} tr-exclusive CHiME-3 sessions: {loaded_names}")
    return noises


def mix_clean_with_noise(
    clean_np: np.ndarray,
    noise_pool: List[np.ndarray],
    snr_min: float = -6.0,
    snr_max: float = 14.0,
) -> tuple:
    """Mix clean waveform with a random non-silent CHiME-3 tr noise segment at Uniform[snr_min, snr_max]."""
    n_full = noise_pool[int(np.random.randint(0, len(noise_pool)))]
    L = len(clean_np)
    max_start = len(n_full) - L
    n_seg = None
    for _ in range(8):
        s = int(np.random.randint(0, max_start + 1))
        cand = n_full[s : s + L]
        if float(np.sqrt(np.mean(cand ** 2))) > 1e-4:
            n_seg = cand
            break
    if n_seg is None:
        n_seg = n_full[:L]

    snr_db = float(np.random.uniform(snr_min, snr_max))
    rms_s = float(np.sqrt(np.mean(clean_np ** 2) + 1e-12))
    rms_n = float(np.sqrt(np.mean(n_seg ** 2) + 1e-12))
    scaled_n = n_seg * (rms_s / (rms_n * (10.0 ** (snr_db / 20.0))))
    noisy = clean_np + scaled_n
    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean_np))))
    if peak > 0.99:
        scale = 0.99 / peak
        clean_np = clean_np * scale
        noisy = noisy * scale
    return clean_np.astype(np.float32), noisy.astype(np.float32)


class PVQDVoiceFilmDataset(Dataset):
    """
    Matches STORM Specs.__getitem__ STFT / cropping / normalization 100% identically,
    and additionally yields (ssl_stats, cond_mask, x_time, y_time_raw) for WavLM-FiLM.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str,
        wavlm_cache: Dict,
        stft_kwargs: Dict,
        spec_transform,
        num_frames: int = 256,
        cond_mode: str = "enroll",
        cond_drop_prob: float = 0.15,
        use_dynamic_mix: bool = False,
        dynamic_mix_prob: float = 0.85,
        noise_pool: Optional[List[np.ndarray]] = None,
    ):
        self.split = split
        self.is_train = split == "tr"
        self.stft_kwargs = stft_kwargs
        self.hop_length = int(stft_kwargs["hop_length"])
        self.num_frames = int(num_frames)
        self.spec_transform = spec_transform
        self.cond_mode = cond_mode
        self.cond_drop_prob = float(cond_drop_prob) if self.is_train else 0.0
        self.use_dynamic_mix = bool(use_dynamic_mix and self.is_train)
        self.dynamic_mix_prob = float(dynamic_mix_prob)
        self.noise_pool = noise_pool

        with open(manifest_path, newline="", encoding="utf-8") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.rows.sort(key=lambda r: r["filename"])
        if not self.rows:
            raise SystemExit(f"No rows with split={split} in {manifest_path}")

        self.noisy_cache = wavlm_cache["noisy"]
        self.clean_cache = wavlm_cache["clean"]
        self.num_layers = int(wavlm_cache["num_layers"])
        self.feat_dim = int(wavlm_cache["feat_dim"])

        # Group utterances by speaker for strictly same-speaker different-sentence enrollment
        self.by_spk: Dict[str, List[str]] = defaultdict(list)
        for r in self.rows:
            self.by_spk[r["speaker_id"]].append(r["filename"])
        for spk in self.by_spk:
            self.by_spk[spk].sort()

    def __len__(self):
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

    def __getitem__(self, i: int):
        r = self.rows[i]
        fn = r["filename"]
        spk = r["speaker_id"]

        x, sr_x = torchaudio.load(r["clean_path"])
        assert sr_x == SR
        if x.size(0) > 1:
            x = x[:1]

        did_dyn = False
        if self.use_dynamic_mix and self.noise_pool and np.random.rand() < self.dynamic_mix_prob:
            x_np, y_np = mix_clean_with_noise(x.squeeze(0).numpy().copy(), self.noise_pool)
            x = torch.from_numpy(x_np).unsqueeze(0)
            y = torch.from_numpy(y_np).unsqueeze(0)
            did_dyn = True
        else:
            y, sr_y = torchaudio.load(r["noisy_path"])
            assert sr_y == SR
            if y.size(0) > 1:
                y = y[:1]

        min_len = min(x.size(-1), y.size(-1))
        x, y = x[..., :min_len].float(), y[..., :min_len].float()

        # Conditioning feature selection
        if self.cond_mode == "enroll":
            ssl_feat, mask_val = self._pick_enrollment_feat(fn, spk)
            need_live_wavlm = False
        else:
            if self.cond_drop_prob > 0.0 and np.random.rand() < self.cond_drop_prob:
                ssl_feat, mask_val = torch.zeros((self.num_layers, self.feat_dim), dtype=torch.float32), 0.0
                need_live_wavlm = False
            elif did_dyn:
                # Signal training_step to extract live WavLM on the dynamically remixed waveform
                ssl_feat = torch.zeros((self.num_layers, self.feat_dim), dtype=torch.float32)
                mask_val = 1.0
                need_live_wavlm = True
            else:
                ssl_feat = self.noisy_cache[fn].float()
                mask_val = 1.0
                need_live_wavlm = False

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

        return (
            X,
            Y,
            ssl_feat,
            torch.tensor([mask_val], dtype=torch.float32),
            x.squeeze(0),
            y.squeeze(0),
            torch.tensor([1 if need_live_wavlm else 0], dtype=torch.int64),
        )


class VoiceFilmDiscriminativeModel(DiscriminativeModel):
    """DiscriminativeModel subclass supporting LoRA + WavLM-FiLM & optional composite loss."""

    def configure_exp07(
        self,
        lr: float,
        loss_mode: str = "mse",
        lambda_sisdr: float = 0.5,
        lambda_mag: float = 0.05,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        live_wavlm_model=None,
    ):
        self.lr = float(lr)
        self.loss_mode = loss_mode
        self.lambda_sisdr = float(lambda_sisdr)
        self.lambda_mag = float(lambda_mag)
        self._exp07_train_loader = train_loader
        self._exp07_val_loader = val_loader
        # Store external frozen WavLM in a 1-element list so PyTorch never registers it in state_dict/EMA
        self._live_wavlm_box = [live_wavlm_model]
        self._val_sisdrs: List[float] = []

    def train_dataloader(self):
        return self._exp07_train_loader

    def val_dataloader(self):
        return self._exp07_val_loader

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable parameters found; call attach_voice_film() first.")
        return torch.optim.Adam(trainable, lr=self.lr, weight_decay=0.0)

    def forward(self, y, ssl_stats=None, cond_mask=None):
        if hasattr(self, "voice_ctx") and self.voice_ctx is not None:
            self.voice_ctx.clear()
            if ssl_stats is not None:
                self.voice_ctx.z_voice = self.voice_projector(ssl_stats, cond_mask=cond_mask)
        try:
            x_hat = super().forward(y)
        finally:
            if hasattr(self, "voice_ctx") and self.voice_ctx is not None:
                self.voice_ctx.clear()
        return x_hat

    def _spec_to_time_diff(self, X_spec: torch.Tensor, target_len: int) -> torch.Tensor:
        # X_spec: (B, 1, F, T) complex
        s_uncomp = safe_spec_back(
            X_spec.squeeze(1),
            spec_factor=self.data_module.spec_factor,
            spec_abs_exponent=self.data_module.spec_abs_exponent,
        )
        return self._istft(s_uncomp, length=target_len)

    def _compute_losses(self, X, Xhat, x_time):
        mse = self._loss(X, Xhat)
        target_len = x_time.size(-1)
        xhat_time = self._spec_to_time_diff(Xhat, target_len)
        sisdrs = torch.stack([safe_si_sdr_torch(x_time[i], xhat_time[i]) for i in range(X.size(0))])
        sisdr_mean = sisdrs.mean()

        if self.loss_mode == "mse":
            return mse, mse.detach(), sisdr_mean.detach()

        mag_x = torch.sqrt(X.real.pow(2) + X.imag.pow(2) + 1e-12)
        mag_xh = torch.sqrt(Xhat.real.pow(2) + Xhat.imag.pow(2) + 1e-12)
        mag_l1 = torch.mean(torch.sum((mag_xh - mag_x).abs().reshape(X.size(0), -1), dim=-1))
        total = mse + self.lambda_mag * mag_l1 - self.lambda_sisdr * sisdr_mean
        return total, mse.detach(), sisdr_mean.detach()

    def _resolve_ssl(self, ssl_feat, cond_mask, y_time, need_live):
        live_wavlm = self._live_wavlm_box[0] if getattr(self, "_live_wavlm_box", None) else None
        if live_wavlm is not None and bool((need_live > 0).any().item()):
            with torch.no_grad():
                live_f = extract_wavlm_layers_pooled(
                    live_wavlm,
                    y_time,
                    num_layers=self.voice_projector.num_layers,
                )
            sel = (need_live > 0).to(ssl_feat.device).unsqueeze(-1)  # (B, 1, 1)
            ssl_feat = torch.where(sel, live_f.to(dtype=ssl_feat.dtype), ssl_feat)
        return ssl_feat

    def training_step(self, batch, batch_idx):
        X, Y, ssl_feat, cond_mask, x_time, y_time, need_live = batch
        ssl_feat = self._resolve_ssl(ssl_feat, cond_mask, y_time, need_live)
        Xhat = self(Y, ssl_stats=ssl_feat, cond_mask=cond_mask)
        total, mse, sisdr = self._compute_losses(X, Xhat, x_time)
        bs = X.size(0)
        self.log("train_loss", total, on_step=True, on_epoch=True, batch_size=bs)
        self.log("train_mse", mse, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train_sisdr", sisdr, on_step=False, on_epoch=True, batch_size=bs)
        return {"loss": total, "mse": mse, "sisdr": sisdr}

    def validation_step(self, batch, batch_idx):
        X, Y, ssl_feat, cond_mask, x_time, y_time, need_live = batch
        Xhat = self(Y, ssl_stats=ssl_feat, cond_mask=cond_mask)
        total, mse, sisdr = self._compute_losses(X, Xhat, x_time)
        bs = X.size(0)
        # Always monitor valid_loss (composite if composite mode, else mse) AND log valid_mse/valid_sisdr
        self.log("valid_loss", total, on_step=False, on_epoch=True, batch_size=bs)
        self.log("valid_mse", mse, on_step=False, on_epoch=True, batch_size=bs)
        self.log("valid_sisdr", sisdr, on_step=False, on_epoch=True, batch_size=bs)
        self._val_sisdrs.append(float(sisdr.item()))
        return total


class Exp07EpochCSVLogger(Callback):
    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self.rows = []
        self._tr_loss_sum = 0.0
        self._tr_mse_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    @staticmethod
    def _pick(m, k):
        return float(m[k]) if k in m else float("nan")

    def on_train_epoch_start(self, trainer, pl_module):
        self._tr_loss_sum = 0.0
        self._tr_mse_sum = 0.0
        self._tr_n = 0
        self._ema_diff = float("nan")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if isinstance(outputs, dict) and "loss" in outputs:
            self._tr_loss_sum += float(outputs["loss"].detach().item())
            self._tr_mse_sum += float(outputs["mse"].detach().item())
            self._tr_n += 1

    def on_validation_epoch_start(self, trainer, pl_module):
        pl_module._val_sisdrs = []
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
        tr_loss = self._tr_loss_sum / n if self._tr_n > 0 else float("nan")
        tr_mse = self._tr_mse_sum / n if self._tr_n > 0 else float("nan")
        val_loss = self._pick(m, "valid_loss")
        val_mse = self._pick(m, "valid_mse")
        val_sisdr = float(np.mean(pl_module._val_sisdrs)) if pl_module._val_sisdrs else float("nan")
        lw = [round(float(x), 3) for x in pl_module.voice_projector.layer_weights().detach().cpu().tolist()]
        row = {
            "epoch": trainer.current_epoch,
            "train_loss": tr_loss,
            "train_mse": tr_mse,
            "valid_loss": val_loss,
            "valid_mse": val_mse,
            "valid_sisdr_crop": val_sisdr,
            "ema_updates": int(pl_module.ema.num_updates) if pl_module.ema.num_updates is not None else 0,
            "ema_max_diff": self._ema_diff,
            "lora_delta_norm": lora_delta_norm(pl_module),
            "film_weight_norm": film_weight_norm(pl_module),
            "wavlm_layer_weights": json.dumps(lw),
        }
        self.rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(self.rows)
        print(
            f"[epoch {row['epoch']:2d}] tr_mse={tr_mse:.3f} | val_loss={val_loss:.3f} val_mse={val_mse:.3f} "
            f"val_sisdr={val_sisdr:.2f} | ||dW_lora||={row['lora_delta_norm']:.3f} "
            f"||W_film||={row['film_weight_norm']:.3f} | lw={lw}"
        )


def parse_batch_limit(v):
    s = str(v)
    return float(s) if "." in s else int(s)


def parse_args():
    ap = argparse.ArgumentParser(description="EXP07: Voice-Conditioned LoRA + WavLM-FiLM on PVQD")
    ap.add_argument("--ckpt", default="checkpoints/wsj0_chime3_ncsnppm.ckpt")
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--wavlm_cache", default="datasets/pvqd_wavlm_l1to6_cache.pt")
    ap.add_argument("--ssl_cache_dir", default="checkpoints/ssl_cache")
    ap.add_argument("--build_stats_json", default="datasets/libri_chime3/build_stats.json")
    ap.add_argument("--chime_bg_dir", default="datasets/chime3_noise_raw/CHiME3/data/audio/16kHz/backgrounds")
    ap.add_argument("--out_dir", default="checkpoints/exp07_film_enroll_r4")
    ap.add_argument("--log_dir", default="./.logs")
    ap.add_argument("--log_name", default=None)

    # Conditioning & LoRA-FiLM architecture
    ap.add_argument("--cond_mode", default="enroll", choices=("blind", "enroll"))
    ap.add_argument("--cond_drop_prob", type=float, default=0.15)
    ap.add_argument("--lora_target", default="all_resblocks")
    ap.add_argument("--lora_rank", type=int, default=4)
    ap.add_argument("--lora_alpha", type=float, default=8.0)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--film_target", default="all_resblocks", choices=("all_resblocks", "dec_all"))
    ap.add_argument("--z_dim", type=int, default=32)
    ap.add_argument("--proj_dropout", type=float, default=0.1)

    # Data augmentation & loss (EXP07-C)
    ap.add_argument("--use_dynamic_mix", action="store_true")
    ap.add_argument("--dynamic_mix_prob", type=float, default=0.85)
    ap.add_argument("--loss_mode", default="mse", choices=("mse", "composite"))
    ap.add_argument("--lambda_sisdr", type=float, default=0.5)
    ap.add_argument("--lambda_mag", type=float, default=0.05)

    # Optimization (matched to EXP03 all_resblocks)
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


def verify_fp32_reload(
    live_model: VoiceFilmDiscriminativeModel,
    base_ckpt: str,
    adapter_path: Path,
    device: torch.device,
) -> Dict:
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    chk = None
    try:
        live_model.eval(no_ema=True)
        torch.manual_seed(0)
        dummy_y = torch.complex(
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
            torch.randn(1, 1, 256, 64, device=device) * 0.15,
        )
        dummy_ssl = torch.randn(1, 6, 1536, device=device)
        m1 = torch.ones((1, 1), device=device)
        m0 = torch.zeros((1, 1), device=device)

        with torch.no_grad():
            y_live_1 = live_model(dummy_y, ssl_stats=dummy_ssl, cond_mask=m1).cpu()
            y_live_0 = live_model(dummy_y, ssl_stats=dummy_ssl, cond_mask=m0).cpu()

        chk = VoiceFilmDiscriminativeModel.load_from_checkpoint(
            base_ckpt,
            map_location="cpu",
            base_dir=".",
            batch_size=1,
            num_workers=0,
            num_eval_files=0,
            lr=1e-4,
            strict=True,
        )
        if not chk._error_loading_ema:
            with torch.no_grad():
                chk.ema.copy_to(list(chk.parameters()))
        load_exp07_adapter_into_model(chk, torch.load(str(adapter_path), map_location="cpu"))
        chk = chk.to(device)
        chk.eval(no_ema=True)

        with torch.no_grad():
            y_chk_1 = chk(dummy_y, ssl_stats=dummy_ssl, cond_mask=m1).cpu()
            y_chk_0 = chk(dummy_y, ssl_stats=dummy_ssl, cond_mask=m0).cpu()
            y_chk_none = chk(dummy_y, ssl_stats=None).cpu()

        diff_1 = float((y_live_1 - y_chk_1).abs().max().item())
        diff_0 = float((y_live_0 - y_chk_0).abs().max().item())
        diff_0_none = float((y_chk_0 - y_chk_none).abs().max().item())
        print(
            f"[verify FP32] reload cond=1: max|y|={diff_1:.3e} | "
            f"cond=0: max|y|={diff_0:.3e} | cond=0 vs None: max|y|={diff_0_none:.3e}"
        )
        assert diff_1 < 1e-5, f"Reload mismatch (cond=1): {diff_1:.3e}"
        assert diff_0 < 1e-5, f"Reload mismatch (cond=0): {diff_0:.3e}"
        assert diff_0_none == 0.0, f"cond_mask=0 must be bit-identical to ssl_stats=None: {diff_0_none:.3e}"
        return {
            "reload_cond1_max_diff": diff_1,
            "reload_cond0_max_diff": diff_0,
            "cond0_vs_none_max_diff": diff_0_none,
        }
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        del chk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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

    # 1) Load frozen B1 pretrained checkpoint + materialize B1 EMA
    model = VoiceFilmDiscriminativeModel.load_from_checkpoint(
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

    # 2) Attach LoRA + zero-init WavLM-FiLM
    _, _, film_info = attach_voice_film(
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
    print(
        f"[exp07] cond={args.cond_mode} dyn_mix={args.use_dynamic_mix} loss={args.loss_mode} | "
        f"lora={film_info['lora_params']:,} proj={film_info['voice_projector_params']:,} "
        f"film={film_info['film_head_params']:,} -> total={film_info['total_trainable_params']:,} "
        f"({film_info['total_trainable_pct']:.3f}%)"
    )

    # 3) Datasets & loaders
    wavlm_cache = torch.load(args.wavlm_cache, map_location="cpu")
    noise_pool = (
        load_tr_chime3_noises(args.build_stats_json, args.chime_bg_dir)
        if args.use_dynamic_mix
        else None
    )
    live_wavlm = None
    if args.use_dynamic_mix and args.cond_mode == "blind":
        print("[wavlm] Dynamic blind mode -> loading frozen WAVLM_BASE on GPU for live tr extraction")
        live_wavlm = load_wavlm_base(args.ssl_cache_dir, device)

    dm = model.data_module
    tr_ds = PVQDVoiceFilmDataset(
        manifest_path=args.manifest,
        split="tr",
        wavlm_cache=wavlm_cache,
        stft_kwargs=dm.stft_kwargs,
        spec_transform=dm.spec_fwd,
        num_frames=dm.num_frames,
        cond_mode=args.cond_mode,
        cond_drop_prob=args.cond_drop_prob,
        use_dynamic_mix=args.use_dynamic_mix,
        dynamic_mix_prob=args.dynamic_mix_prob,
        noise_pool=noise_pool,
    )
    cv_ds = PVQDVoiceFilmDataset(
        manifest_path=args.manifest,
        split="cv",
        wavlm_cache=wavlm_cache,
        stft_kwargs=dm.stft_kwargs,
        spec_transform=dm.spec_fwd,
        num_frames=dm.num_frames,
        cond_mode=args.cond_mode,
        cond_drop_prob=0.0,
        use_dynamic_mix=False,
    )
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    cv_loader = DataLoader(cv_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    print(f"[data] PVQD tr={len(tr_ds)}  cv={len(cv_ds)}  cond_drop={args.cond_drop_prob}")

    # 4) Move to GPU, rebuild EMA, configure trainer
    model = model.to(device)
    model.ema = ExponentialMovingAverage(list(model.parameters()), decay=model.ema_decay)
    model._error_loading_ema = False
    model.configure_exp07(
        lr=args.lr,
        loss_mode=args.loss_mode,
        lambda_sisdr=args.lambda_sisdr,
        lambda_mag=args.lambda_mag,
        train_loader=tr_loader,
        val_loader=cv_loader,
        live_wavlm_model=live_wavlm,
    )

    for stale in out_dir.glob("best_exp07*.ckpt"):
        stale.unlink()

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best_exp07",
        monitor="valid_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,
        auto_insert_metric_name=False,
        verbose=True,
    )
    curve_cb = Exp07EpochCSVLogger(out_dir / "training_curves.csv")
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

    film_info["cond_mode"] = args.cond_mode
    film_info["use_dynamic_mix"] = bool(args.use_dynamic_mix)
    film_info["loss_mode"] = args.loss_mode
    payload = extract_exp07_adapter_payload(
        model=model,
        config=film_info,
        base_ckpt=args.ckpt,
        metrics={
            "best_valid_loss": best_val,
            "epoch": raw.get("epoch"),
            "global_step": raw.get("global_step"),
            "lora_delta_norm": lora_delta_norm(model),
            "film_weight_norm": film_weight_norm(model),
            "wavlm_layer_weights": [round(float(x), 4) for x in model.voice_projector.layer_weights().detach().cpu().tolist()],
        },
    )
    adapter_path = out_dir / "voice_film_adapter.pt"
    torch.save(payload, str(adapter_path))
    (out_dir / "voice_film_config.json").write_text(json.dumps(film_info, indent=2), encoding="utf-8")
    mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[export] saved voice_film_adapter.pt -> {adapter_path} ({mb:.2f} MB)")

    if not args.keep_raw_ckpt and best_raw.is_file():
        os.remove(best_raw)

    verify_info = verify_fp32_reload(model, args.ckpt, adapter_path, device)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    meta = {
        "args": vars(args),
        "film_info": film_info,
        "best_valid_loss": best_val,
        "epochs_done": trainer.current_epoch + 1,
        "wall_time_s": round(wall, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "verify_fp32": verify_info,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {wall / 60:.1f} min, best_val={best_val:.4f}, peak_vram={peak_vram:.2f} GB")


if __name__ == "__main__":
    main()
