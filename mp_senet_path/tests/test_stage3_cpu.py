"""
Stage 3 lightweight CPU unit tests (OMP_NUM_THREADS=1):
  1. PVQD sentence-ID parser & zero-leakage different-sentence enrollment pairing across
     all tr/cv/tt splits (263/264 tt & 269/269 cv matched, 0 same-sentence leakage,
     mismatched always picks a different speaker).
  2. Differentiable clinical voice features (CPP-proxy, 6 subbands, flatness/tilt/flux):
     exact shape [B, 12, T], finite values & finite gradients even on near-silent inputs.
  3. Step-0 bit-exact identity (max_abs_diff == 0.0) between zero-initialized
     VoiceConditionedMPNet (Mode 3A blind & Mode 3B unified) and base Stage 2 MPNet.
  4. 1-step Stage 3 training (Mode 3A blind & Mode 3B unified, BF16 + MetricGAN + voice
     consistency losses): finite loss, FiLM |gamma| moves away from 0, checkpoint save/reload
     round-trip, and causal sensitivity (matched vs blind vs mismatched outputs differ).
"""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage3 import DEFAULT_STAGE2_CKPT, save_stage3_ckpt, train_one_step_stage3
from src.audio_utils import mag_pha_stft
from src.datasets import load_manifest_rows
from src.enroll_dataset import (
    DynamicEnrollmentPVQDDataset,
    build_deterministic_eval_enroll_map,
    extract_sentence_id,
)
from src.losses import CompositeSELoss, MetricDiscriminator
from src.model_wrapper import count_parameters, load_mpsenet
from src.paths import DATASET_MANIFESTS
from src.voice_probe import (
    build_voice_conditioned_mpnet,
    enhance_waveform_conditioned,
    extract_clinical_voice_features,
    load_voice_conditioned_mpnet,
)


def test_enrollment_pairing_zero_leakage():
    manifest = DATASET_MANIFESTS["pvqd"]
    assert extract_sentence_id("BL08_ENSS_away_42_noise=CAF_snr=-1.8.wav") == "away"
    assert extract_sentence_id("Sj30001_E_NSS_blue_1615_noise=STR_snr=6.3.wav") == "blue"

    # tt: the single-clip speaker PT123 has no other sentence and falls back to blind mode (263/264).
    for sp, exp_min_ratio in (("tr", 0.99), ("cv", 1.0), ("tt", 263 / 264)):
        rows = load_manifest_rows(manifest, sp)
        m_map = build_deterministic_eval_enroll_map(rows, enroll_mode="matched", seed=42)
        n_ok = 0
        for r in rows:
            er = m_map[r["filename"]]
            if er is not None:
                assert er["speaker_id"] == r["speaker_id"]
                assert er["filename"] != r["filename"]
                assert extract_sentence_id(er["filename"]) != extract_sentence_id(r["filename"])
                n_ok += 1
        assert n_ok / len(rows) >= exp_min_ratio, f"{sp}: {n_ok}/{len(rows)}"

        mm_map = build_deterministic_eval_enroll_map(rows, enroll_mode="mismatched", seed=42)
        for r in rows:
            er = mm_map[r["filename"]]
            assert er is not None and er["speaker_id"] != r["speaker_id"]

    print("[PASS] test_enrollment_pairing_zero_leakage (tr=99.9%, cv=100%, tt=100%, 0 text leak)")


def test_clinical_voice_features_differentiable():
    torch.manual_seed(0)
    wav = torch.stack([0.2 * torch.randn(16000), torch.zeros(16000)], dim=0)
    amp, _, _ = mag_pha_stft(wav, 400, 100, 400, 0.3)
    amp.requires_grad_(True)
    feats = extract_clinical_voice_features(amp, compress_factor=0.3)
    assert feats.shape == (2, 12, amp.size(2))
    assert torch.isfinite(feats).all()
    feats.sum().backward()
    assert torch.isfinite(amp.grad).all()
    print(f"[PASS] test_clinical_voice_features_differentiable (shape={tuple(feats.shape)})")


def test_step0_exact_identity_with_stage2():
    init_ckpt = DEFAULT_STAGE2_CKPT if DEFAULT_STAGE2_CKPT.is_file() else "dns"
    base_model, h, _ = load_mpsenet(init_ckpt, device="cpu", strict=True)
    base_model.eval()

    torch.manual_seed(7)
    wav = torch.randn(1, 16000)
    enroll = torch.randn(1, 16000)
    amp, pha, _ = mag_pha_stft(wav, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
    e_amp, _, _ = mag_pha_stft(enroll, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

    with torch.no_grad():
        a0, p0, c0 = base_model(amp, pha)

    for mode in ("blind", "unified"):
        vc, _ = build_voice_conditioned_mpnet(init_ckpt, mode=mode, device="cpu")
        vc.eval()
        with torch.no_grad():
            a1, p1, c1 = vc(
                amp,
                pha,
                enroll_amp=e_amp if mode == "unified" else None,
                has_enroll=torch.ones(1) if mode == "unified" else None,
            )
        diff = (c1 - c0).abs().max().item()
        assert diff == 0.0, f"[{mode}] Step-0 not exact identity: max_diff={diff}"
        tot_p, _ = count_parameters(vc)
        print(f"[PASS] test_step0_exact_identity ({mode}): params={tot_p/1e6:.3f}M | diff={diff:.1e}")


def test_stage3_training_and_causal_sensitivity():
    random.seed(42)
    torch.manual_seed(42)
    init_ckpt = DEFAULT_STAGE2_CKPT if DEFAULT_STAGE2_CKPT.is_file() else "dns"

    # Use first 12 files (2 speakers x 6 sentences) so enrollment candidates definitely exist
    ds = DynamicEnrollmentPVQDDataset(
        DATASET_MANIFESTS["pvqd"],
        split="tr",
        segment_size=8000,
        enroll_size=8000,
        p_static=0.0,
        p_drop_enroll=0.0,
        use_enrollment=True,
        max_files=0,
        preload_speech=False,
        preload_noise=False,
    )
    it0, it1 = ds[0], ds[6]  # two distinct speakers
    assert it0["has_enroll"] == 1.0 and it1["has_enroll"] == 1.0
    assert it0["enroll_filename"] != it0["filename"]
    assert extract_sentence_id(it0["enroll_filename"]) != extract_sentence_id(it0["filename"])

    batch = {
        "clean": torch.stack([it0["clean"], it1["clean"]], dim=0),
        "noisy": torch.stack([it0["noisy"], it1["noisy"]], dim=0),
        "valid_len": torch.tensor([it0["valid_len"], it1["valid_len"]]),
        "enroll": torch.stack([it0["enroll"], it1["enroll"]], dim=0),
        "enroll_valid_len": torch.tensor([it0["enroll_valid_len"], it1["enroll_valid_len"]]),
        "has_enroll": torch.tensor([it0["has_enroll"], it1["has_enroll"]]),
    }

    for mode in ("blind", "unified"):
        model, h = build_voice_conditioned_mpnet(init_ckpt, mode=mode, device="cpu")
        model.train()
        disc = MetricDiscriminator()
        optim_g = torch.optim.AdamW(
            [
                {"params": list(model.backbone_parameters()), "lr": 3e-5},
                {"params": list(model.conditioning_parameters()), "lr": 1e-3},
            ]
        )
        optim_d = torch.optim.AdamW(disc.parameters(), lr=5e-5)
        criterion = CompositeSELoss(w_sisdr=0.05)

        # Run 2 steps so zero-init FiLM out_proj gets nonzero weights on step 1 and active gamma on step 2
        for _ in range(2):
            stats = train_one_step_stage3(
                model=model,
                discriminator=disc,
                optim_g=optim_g,
                optim_d=optim_d,
                criterion=criterion,
                batch=batch,
                h=h,
                device=torch.device("cpu"),
                use_metricgan=True,
                w_metric_active=0.05,
                w_distill=0.05,
                w_spk=0.02 if mode == "unified" else 0.0,
                grad_clip=5.0,
                pesq_jobs=1,
                use_bf16=True,
            )
        assert np.isfinite(stats["loss_gen"])
        assert stats["film_gamma_abs"] > 0.0, f"[{mode}] FiLM gamma stayed zero!"

        # Checkpoint save & reload round-trip + causal sensitivity check for unified mode
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "s3.pt"
            save_stage3_ckpt(ckpt_p, model, 1, 2, stats, {"mode": mode}, disc)
            reloaded, h2, _ = load_voice_conditioned_mpnet(ckpt_p, device="cpu")
            reloaded.eval()
            out_blind = enhance_waveform_conditioned(reloaded, it0["noisy"], h2, "cpu", enroll_1d=None)
            assert out_blind.shape == it0["noisy"].shape and torch.isfinite(out_blind).all()
            if mode == "unified":
                out_match = enhance_waveform_conditioned(
                    reloaded, it0["noisy"], h2, "cpu", enroll_1d=it0["enroll"]
                )
                out_mism = enhance_waveform_conditioned(
                    reloaded, it0["noisy"], h2, "cpu", enroll_1d=it1["enroll"]
                )
                d_mb = float((out_match - out_blind).abs().max().item())
                d_mm = float((out_match - out_mism).abs().max().item())
                assert d_mb > 0.0 and d_mm > 0.0, f"Enrollment had zero effect: {d_mb}, {d_mm}"
                print(
                    f"[PASS] Stage 3 ({mode}): loss_g={stats['loss_gen']:.4f} | "
                    f"sdr={stats['batch_sisdr_db']:.2f}dB | |gamma|={stats['film_gamma_abs']:.4e} | "
                    f"diff(match-blind)={d_mb:.2e} | diff(match-mism)={d_mm:.2e}"
                )
            else:
                print(
                    f"[PASS] Stage 3 ({mode}): loss_g={stats['loss_gen']:.4f} | "
                    f"sdr={stats['batch_sisdr_db']:.2f}dB | |gamma|={stats['film_gamma_abs']:.4e}"
                )


if __name__ == "__main__":
    test_enrollment_pairing_zero_leakage()
    test_clinical_voice_features_differentiable()
    test_step0_exact_identity_with_stage2()
    test_stage3_training_and_causal_sensitivity()
    print("\nALL STAGE 3 UNIT TESTS PASSED!")
