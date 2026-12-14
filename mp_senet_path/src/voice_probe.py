"""
Stage 3 Core Architecture: Voice-Conditioned MP-SENet with Zero-Initialized FiLM.

Components:
  1. extract_clinical_voice_features(amp):
     Differentiable clinical dysphonia biomarkers computed directly from compressed
     magnitude spectrogram [B, F=201, T] (16 kHz, n_fft=400, 40 Hz/bin):
       - Differentiable Cepstral Peak Prominence proxy (CPP-proxy: peak-minus-mean & std
         in quefrency bins 32..200 corresponding to 80..500 Hz pitch range) -> Breathiness/Dysphonia
       - 6 clinical subband log-energy ratios (80-320, 320-1k, 1k-2.5k, 2.5k-4k, 4k-6k, 6k-8k Hz)
       - Low/High band spectral flatness (Wiener entropy), spectral tilt, spectral flux
       Total: 12 explicit acoustic channels [B, 12, T].
  2. VoiceProbeBranch:
     Lightweight dual-stem acoustic encoder (2D spectrogram CNN + 1D clinical feature CNN)
     followed by Attentive Statistics Pooling (ASP: attention-weighted mean + std over time)
     to focus on voiced frames and output a fixed utterance-level voice vector z in R^128.
  3. VoiceFiLMGenerator:
     Maps z_voice in R^128 -> per-site (gamma, beta) for all 4 TSTransformer blocks +
     MaskDecoder + PhaseDecoder (6 sites x 2 x 64 = 768 channels).
     Final projection is STRICTLY ZERO-INITIALIZED (weight=0, bias=0), and gamma is smoothly
     bounded via `0.5 * tanh(raw_gamma)` -> guarantees exact step-0 equivalence to Stage 2!
  4. VoiceConditionedMPNet:
     Supports:
       - mode="blind"   (Mode 3A): z_voice from blind_probe(noisy_amp) only.
       - mode="unified" (Mode 3B): gated fusion of blind_probe(noisy_amp) and
         enroll_probe(enroll_amp) with conditioning dropout so the same model supports
         Matched Enrollment, Blind Fallback (has_enroll=0), and Mismatched causal ablation!
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio_utils import mag_pha_istft, mag_pha_stft, pad_to_hop_multiple, rms_normalize
from src.model_wrapper import AttrDict, MPNet, load_mpsenet

FILM_SITES = ("ts_0", "ts_1", "ts_2", "ts_3", "mask_dec", "phase_dec")
# Clinical subband bin edges for sr=16000, n_fft=400 (df = 40 Hz, F = 201)
CLINICAL_BANDS = (
    (2, 8),      # 80 - 320 Hz (F0 / fundamental)
    (8, 25),     # 320 - 1000 Hz (F1 / low harmonics)
    (25, 63),    # 1000 - 2520 Hz (F2 / vowel formants)
    (63, 100),   # 2520 - 4000 Hz (F3 / roughness)
    (100, 150),  # 4000 - 6000 Hz (breathiness / glottal aspiration)
    (150, 201),  # 6000 - 8000 Hz (high-freq frication / aspiration tail)
)


def extract_clinical_voice_features(
    amp: torch.Tensor, compress_factor: float = 0.3
) -> torch.Tensor:
    """
    Extract 12 differentiable frame-level clinical dysphonia features from compressed
    magnitude spectrogram `amp` [B, F=201, T] in FP32.
    Returns [B, 12, T].
    """
    amp_f = amp.float().clamp_min(1e-5)
    # True log-magnitude (since amp = |X|^compress_factor)
    log_mag = torch.log(amp_f) / float(compress_factor)  # [B, F, T]
    lin_pow = torch.pow(amp_f, 2.0 / float(compress_factor)).clamp_min(1e-10)

    # 1) Differentiable Cepstral Peak Prominence proxy (CPP-proxy)
    # Real cepstrum via irfft along frequency axis -> [B, 2*(F-1)=400, T]
    ceps = torch.fft.irfft(log_mag, dim=1)
    # Quefrency bins 32..200 cover F0 in [80 Hz, 500 Hz] at 16 kHz
    q_hi = min(200, ceps.size(1))
    q_lo = min(32, q_hi - 4)
    ceps_pitch = ceps[:, q_lo:q_hi, :]  # [B, Q, T]
    cpp_peak = ceps_pitch.max(dim=1).values
    cpp_mean = ceps_pitch.mean(dim=1)
    cpp_std = ceps_pitch.std(dim=1, unbiased=False)
    cpp_prom = (cpp_peak - cpp_mean).unsqueeze(1)  # [B, 1, T]
    cpp_disp = cpp_std.unsqueeze(1)                # [B, 1, T]

    # 2) 6 clinical subband relative log-energy ratios
    total_pow = lin_pow[:, 2:, :].mean(dim=1, keepdim=True).clamp_min(1e-10)
    total_log_e = torch.log(total_pow)
    band_feats = []
    for lo, hi in CLINICAL_BANDS:
        hi_c = min(hi, lin_pow.size(1))
        lo_c = min(lo, hi_c - 1)
        b_pow = lin_pow[:, lo_c:hi_c, :].mean(dim=1, keepdim=True).clamp_min(1e-10)
        band_feats.append(torch.log(b_pow) - total_log_e)
    band_ratios = torch.cat(band_feats, dim=1)  # [B, 6, T]

    # 3) Spectral flatness (Wiener entropy = geom_mean / arith_mean) in low & high bands
    def _flatness(lo_b: int, hi_b: int) -> torch.Tensor:
        sub_p = lin_pow[:, lo_b:hi_b, :]
        geo = torch.exp(torch.log(sub_p).mean(dim=1, keepdim=True))
        ari = sub_p.mean(dim=1, keepdim=True).clamp_min(1e-10)
        return (geo / ari).clamp(0.0, 1.0)

    flat_low = _flatness(8, min(63, lin_pow.size(1)))    # 320 - 2520 Hz
    flat_high = _flatness(63, min(201, lin_pow.size(1))) # 2520 - 8000 Hz

    # 4) Spectral tilt (high breathiness band vs harmonic low band)
    e_low = torch.log(lin_pow[:, 2:25, :].mean(dim=1, keepdim=True).clamp_min(1e-10))
    e_high = torch.log(lin_pow[:, 100:201, :].mean(dim=1, keepdim=True).clamp_min(1e-10))
    tilt = (e_high - e_low) * 0.1  # scaled ~O(1)

    # 5) Frame-to-frame spectral flux (aperiodicity / jitter / shimmer proxy)
    diff_mag = torch.zeros_like(amp_f)
    if amp_f.size(2) > 1:
        diff_mag[:, :, 1:] = (amp_f[:, :, 1:] - amp_f[:, :, :-1]).abs()
    flux = diff_mag.mean(dim=1, keepdim=True)

    feats = torch.cat(
        [cpp_prom, cpp_disp, band_ratios * 0.2, flat_low, flat_high, tilt, flux], dim=1
    )  # [B, 12, T]
    return torch.clamp(feats, -10.0, 10.0)


class AttentiveStatsPooling(nn.Module):
    """Attention-weighted temporal mean & std pooling over active speech frames."""

    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )

    def forward(
        self, x: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: [B, C, T], frame_mask: optional [B, T] bool (True = valid frame)
        logits = self.attn(x).squeeze(1)  # [B, T]
        if frame_mask is not None:
            logits = logits.masked_fill(~frame_mask, -1e4)
        w = torch.softmax(logits.float(), dim=-1).unsqueeze(1)  # [B, 1, T]
        x_f = x.float()
        mean = torch.sum(w * x_f, dim=-1)  # [B, C]
        var = torch.sum(w * (x_f - mean.unsqueeze(-1)).pow(2), dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)  # [B, 2C]


class VoiceProbeBranch(nn.Module):
    """
    Lightweight acoustic voice-quality encoder (~170k params).
    Combines a strided 2D spectrogram CNN with explicit 12-channel clinical voice biomarkers
    and Attentive Statistics Pooling -> utterance-level voice embedding z in R^z_dim.
    """

    def __init__(self, z_dim: int = 128, compress_factor: float = 0.3):
        super().__init__()
        self.z_dim = int(z_dim)
        self.compress_factor = float(compress_factor)

        # Strided 2D CNN over [B, 1, F=201, T] -> downsample F while keeping T
        self.spec_cnn = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        # Explicit clinical biomarkers branch [B, 12, T] -> [B, 32, T]
        self.clin_net = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
        )
        # Temporal fusion [B, 96, T] -> ASP [B, 192] -> z [B, z_dim]
        self.fuse_t = nn.Sequential(
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.asp = AttentiveStatsPooling(96, hidden_dim=32)
        self.proj = nn.Sequential(
            nn.Linear(192, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(),
        )

    def forward(
        self, amp: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # amp: [B, F, T]
        clin = extract_clinical_voice_features(amp, self.compress_factor)  # [B, 12, T]
        h_clin = self.clin_net(clin)                                       # [B, 32, T]
        h_spec = self.spec_cnn(amp.unsqueeze(1)).mean(dim=2)               # [B, 64, T]
        h = self.fuse_t(torch.cat([h_spec, h_clin], dim=1))                # [B, 96, T]
        pooled = self.asp(h, frame_mask=frame_mask)                        # [B, 192]
        return self.proj(pooled)                                           # [B, z_dim]


class VoiceFiLMGenerator(nn.Module):
    """
    Zero-initialized FiLM parameter generator producing bounded (gamma, beta) for
    all 6 MPNet modulation sites (4 TSTransformer blocks + MaskDecoder + PhaseDecoder).
    """

    def __init__(
        self,
        z_dim: int = 128,
        channels: int = 64,
        sites: Tuple[str, ...] = FILM_SITES,
        gamma_scale: float = 0.5,
    ):
        super().__init__()
        self.sites = tuple(sites)
        self.channels = int(channels)
        self.gamma_scale = float(gamma_scale)

        self.mlp = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(z_dim, len(self.sites) * 2 * self.channels)
        # STRICT ZERO INITIALIZATION -> step 0 is 100% identical to unconditioned Stage 2 MPNet!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self, z: torch.Tensor
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        # z: [B, z_dim]
        b = z.size(0)
        raw = self.out_proj(self.mlp(z.float()))  # [B, n_sites * 2 * C]
        raw = raw.view(b, len(self.sites), 2, self.channels, 1, 1)
        out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx, name in enumerate(self.sites):
            gamma = self.gamma_scale * torch.tanh(raw[:, idx, 0])  # bounded in (-0.5, +0.5)
            beta = raw[:, idx, 1]
            out[name] = (gamma, beta)
        return out


class VoiceConditionedMPNet(nn.Module):
    """
    Voice-Conditioned MP-SENet (Stage 3).

    Modes:
      - mode="blind"   (Mode 3A): uses blind_probe(noisy_amp) -> VoiceFiLMGenerator -> MPNet.
      - mode="unified" (Mode 3B): combines blind_probe(noisy_amp) + enroll_probe(enroll_amp)
        with gated fusion + learnable null embedding when enrollment is absent (`has_enroll=0`).
    """

    def __init__(
        self,
        backbone: MPNet,
        mode: str = "unified",
        z_dim: int = 128,
        gamma_scale: float = 0.5,
    ):
        super().__init__()
        if mode not in ("blind", "unified"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'blind' or 'unified'")
        self.backbone = backbone
        self.h = backbone.h
        self.mode = mode
        self.z_dim = int(z_dim)

        c_dim = int(self.h.dense_channel)
        comp = float(self.h.compress_factor)

        self.blind_probe = VoiceProbeBranch(z_dim=z_dim, compress_factor=comp)
        if mode == "unified":
            self.enroll_probe = VoiceProbeBranch(z_dim=z_dim, compress_factor=comp)
            self.null_enroll = nn.Parameter(torch.zeros(1, z_dim))
            self.fusion = nn.Sequential(
                nn.Linear(z_dim * 2 + 1, z_dim),
                nn.LayerNorm(z_dim),
                nn.SiLU(),
            )
        else:
            self.enroll_probe = None
            self.null_enroll = None
            self.fusion = None

        self.film_gen = VoiceFiLMGenerator(
            z_dim=z_dim, channels=c_dim, sites=FILM_SITES, gamma_scale=gamma_scale
        )

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        self.backbone.set_grad_checkpointing(enabled)

    def backbone_parameters(self):
        return self.backbone.parameters()

    def conditioning_parameters(self):
        params = list(self.blind_probe.parameters()) + list(self.film_gen.parameters())
        if self.mode == "unified":
            params += list(self.enroll_probe.parameters())
            params += [self.null_enroll]
            params += list(self.fusion.parameters())
        return params

    def encode_voice(
        self,
        noisy_amp: torch.Tensor,
        enroll_amp: Optional[torch.Tensor] = None,
        has_enroll: Optional[torch.Tensor] = None,
        noisy_frame_mask: Optional[torch.Tensor] = None,
        enroll_frame_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        z_blind = self.blind_probe(noisy_amp, frame_mask=noisy_frame_mask)
        if self.mode == "blind":
            return z_blind, z_blind, None

        b = noisy_amp.size(0)
        if enroll_amp is None:
            has_e = torch.zeros((b, 1), device=noisy_amp.device, dtype=torch.float32)
            z_enroll = self.null_enroll.expand(b, -1)
        else:
            z_enroll_raw = self.enroll_probe(enroll_amp, frame_mask=enroll_frame_mask)
            if has_enroll is None:
                has_e = torch.ones((b, 1), device=noisy_amp.device, dtype=torch.float32)
            else:
                has_e = has_enroll.to(device=noisy_amp.device, dtype=torch.float32).view(b, 1)
            z_enroll = has_e * z_enroll_raw + (1.0 - has_e) * self.null_enroll.expand(b, -1)

        z_voice = self.fusion(torch.cat([z_blind, z_enroll, has_e], dim=-1))
        return z_voice, z_blind, z_enroll

    def forward(
        self,
        noisy_amp: torch.Tensor,
        noisy_pha: torch.Tensor,
        enroll_amp: Optional[torch.Tensor] = None,
        has_enroll: Optional[torch.Tensor] = None,
        noisy_frame_mask: Optional[torch.Tensor] = None,
        enroll_frame_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        z_voice, z_blind, z_enroll = self.encode_voice(
            noisy_amp=noisy_amp,
            enroll_amp=enroll_amp,
            has_enroll=has_enroll,
            noisy_frame_mask=noisy_frame_mask,
            enroll_frame_mask=enroll_frame_mask,
        )
        film_params = self.film_gen(z_voice)
        denoised_amp, denoised_pha, denoised_com = self.backbone(
            noisy_amp, noisy_pha, film_params=film_params
        )
        if return_aux:
            aux = {
                "z_voice": z_voice,
                "z_blind": z_blind,
                "z_enroll": z_enroll,
                "film_params": film_params,
            }
            return denoised_amp, denoised_pha, denoised_com, aux
        return denoised_amp, denoised_pha, denoised_com


def compute_voice_consistency_losses(
    model: VoiceConditionedMPNet,
    clean_mag: torch.Tensor,
    z_blind: torch.Tensor,
    z_enroll: Optional[torch.Tensor],
    has_enroll: Optional[torch.Tensor],
    clean_frame_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Lightweight self-supervised voice representation regularization:
      1) Noise-invariance distillation: encourages `blind_probe(noisy)` to align with
         detached clean-speech voice embedding `probe(clean)` (works in BOTH Mode 3A and 3B!).
      2) Sentence-invariant speaker alignment (Mode 3B only): when `has_enroll == 1`,
         encourages `enroll_probe(different_sentence)` to align with `enroll_probe(clean)`
         and contrast against other speakers in the batch via InfoNCE.
    """
    # Clean reference embedding from the appropriate probe
    if model.mode == "unified" and model.enroll_probe is not None:
        z_clean = model.enroll_probe(clean_mag, frame_mask=clean_frame_mask)
    else:
        with torch.no_grad():
            z_clean = model.blind_probe(clean_mag, frame_mask=clean_frame_mask)

    # 1) Noise-invariance cosine distillation for blind_probe
    zb_n = F.normalize(z_blind.float(), dim=-1)
    zc_det = F.normalize(z_clean.detach().float(), dim=-1)
    loss_distill = (1.0 - (zb_n * zc_det).sum(dim=-1)).mean()

    loss_spk = torch.zeros((), device=clean_mag.device, dtype=torch.float32)
    if (
        model.mode == "unified"
        and z_enroll is not None
        and has_enroll is not None
        and float(has_enroll.sum().item()) > 0.0
    ):
        mask = has_enroll.to(clean_mag.device).bool().view(-1)
        ze_m = F.normalize(z_enroll[mask].float(), dim=-1)
        zc_m = F.normalize(z_clean[mask].float(), dim=-1)
        if ze_m.size(0) >= 2:
            # Symmetric InfoNCE across enrolled items in the batch
            logits = torch.matmul(ze_m, zc_m.t()) / temperature
            labels = torch.arange(ze_m.size(0), device=clean_mag.device)
            loss_spk = 0.5 * (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
            )
        else:
            loss_spk = (1.0 - (ze_m * zc_m).sum(dim=-1)).mean()

    return loss_distill, loss_spk


def build_voice_conditioned_mpnet(
    init_ckpt: Union[str, Path],
    mode: str = "unified",
    z_dim: int = 128,
    gamma_scale: float = 0.5,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[VoiceConditionedMPNet, AttrDict]:
    """Warm-start VoiceConditionedMPNet from a Stage 2 (or official) MPNet checkpoint."""
    backbone, h, _ = load_mpsenet(init_ckpt, device=device, strict=True)
    vc_model = VoiceConditionedMPNet(
        backbone=backbone, mode=mode, z_dim=z_dim, gamma_scale=gamma_scale
    ).to(device)
    return vc_model, h


def load_voice_conditioned_mpnet(
    ckpt_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[VoiceConditionedMPNet, AttrDict, dict]:
    """Load a saved Stage 3 VoiceConditionedMPNet checkpoint cleanly."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Stage 3 checkpoint not found: {p}")
    payload = torch.load(str(p), map_location=device, weights_only=False)
    sibling_cfg = p.parent / "config.json"
    from src.model_wrapper import load_config

    h = load_config(sibling_cfg if sibling_cfg.is_file() else None)
    vc_cfg = payload.get("vc_config", {})
    mode = vc_cfg.get("mode", "unified")
    z_dim = int(vc_cfg.get("z_dim", 128))
    gamma_scale = float(vc_cfg.get("gamma_scale", 0.5))

    backbone = MPNet(h).to(device)
    vc_model = VoiceConditionedMPNet(
        backbone=backbone, mode=mode, z_dim=z_dim, gamma_scale=gamma_scale
    ).to(device)
    vc_model.load_state_dict(payload["vc_model"], strict=True)
    return vc_model, h, payload


@torch.no_grad()
def enhance_waveform_conditioned(
    model: VoiceConditionedMPNet,
    noisy_1d: torch.Tensor,
    h: AttrDict,
    device: Union[str, torch.device],
    enroll_1d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Whole-utterance enhancement for VoiceConditionedMPNet.
    If `enroll_1d` is provided (and mode=='unified'), extracts speaker enrollment embedding
    from RMS-normalized clean enrollment utterance; otherwise runs in blind mode.
    Returns float32 CPU 1D tensor of exact length T_orig.
    """
    noisy = noisy_1d.reshape(-1).to(device=device, dtype=torch.float32)
    t_orig = noisy.shape[0]
    noisy_norm, norm_factor = rms_normalize(noisy)
    noisy_pad, _ = pad_to_hop_multiple(noisy_norm, hop_size=int(h.hop_size))
    t_pad = noisy_pad.shape[0]

    noisy_amp, noisy_pha, _ = mag_pha_stft(
        noisy_pad.unsqueeze(0),
        n_fft=int(h.n_fft),
        hop_size=int(h.hop_size),
        win_size=int(h.win_size),
        compress_factor=float(h.compress_factor),
    )

    enroll_amp = None
    has_enroll = None
    if enroll_1d is not None and model.mode == "unified":
        enroll = enroll_1d.reshape(-1).to(device=device, dtype=torch.float32)
        enroll_norm, _ = rms_normalize(enroll)
        enroll_pad, _ = pad_to_hop_multiple(enroll_norm, hop_size=int(h.hop_size))
        enroll_amp, _, _ = mag_pha_stft(
            enroll_pad.unsqueeze(0),
            n_fft=int(h.n_fft),
            hop_size=int(h.hop_size),
            win_size=int(h.win_size),
            compress_factor=float(h.compress_factor),
        )
        has_enroll = torch.ones((1, 1), device=device, dtype=torch.float32)

    amp_g, pha_g, _ = model(
        noisy_amp, noisy_pha, enroll_amp=enroll_amp, has_enroll=has_enroll
    )
    audio_g = mag_pha_istft(
        amp_g,
        pha_g,
        n_fft=int(h.n_fft),
        hop_size=int(h.hop_size),
        win_size=int(h.win_size),
        compress_factor=float(h.compress_factor),
        length=t_pad,
    ).squeeze(0)
    audio_g = audio_g[:t_orig] / norm_factor
    return audio_g.detach().cpu().float()
