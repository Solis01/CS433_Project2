"""
Stage 2 lightweight CPU unit tests (OMP_NUM_THREADS=1):
  1. CHiME-3 tr noise session loader: exactly 9 tr sessions (BUSx2, CAFx2, PEDx2, STRx3),
     ZERO overlap with cv/tt noise sessions from build_stats.json.
  2. mix_at_snr: empirical SNR matches target SNR (-6, 0, 7, 14 dB) within < 0.05 dB, peak <= 0.99.
  3. DynamicPVQDDataset: refuses split != 'tr', zero speaker overlap vs cv/tt, generates distinct
     online mixtures across repeated calls, exact unit-RMS on active region & zero padded tail.
  4. apply_batch_specmix: exact physical linearity (clean == noisy -> clean_mix == noisy_mix),
     preserves zero-padded tails and unit RMS, finite values.
  5. 1-step Stage 2 training with DynamicPVQDDataset + SpecMix + BF16 (both S2-A and S2-B).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage1 import train_one_step
from src.datasets import assert_speaker_disjoint, load_manifest_rows
from src.dynamic_aug import (
    DynamicPVQDDataset,
    apply_batch_specmix,
    load_tr_chime3_noise_sessions,
    mix_at_snr,
)
from src.losses import CompositeSELoss, MetricDiscriminator
from src.model_wrapper import load_mpsenet
from src.paths import CHIME3_BUILD_STATS, DATASET_MANIFESTS


def test_tr_noise_sessions_strict_disjointness():
    tr_sessions = load_tr_chime3_noise_sessions()
    counts = {k: len(v) for k, v in tr_sessions.items()}
    assert counts == {"BUS": 2, "CAF": 2, "PED": 2, "STR": 3}, f"Unexpected counts: {counts}"

    bs = json.loads(CHIME3_BUILD_STATS.read_text(encoding="utf-8"))
    tr_names = {p.name for fl in tr_sessions.values() for p in fl}
    cv_names = {fn for fl in bs["noise_sessions"]["cv"].values() for fn in fl}
    tt_names = {fn for fl in bs["noise_sessions"]["tt"].values() for fn in fl}
    assert len(tr_names) == 9
    assert not (tr_names & cv_names)
    assert not (tr_names & tt_names)
    print(f"[PASS] test_tr_noise_sessions_strict_disjointness (9 tr sessions, 0 cv/tt overlap)")


def test_mix_at_snr_accuracy():
    rng = np.random.RandomState(0)
    clean = 0.08 * rng.randn(32000).astype(np.float32)
    noise = 0.15 * rng.randn(32000).astype(np.float32)
    for target_snr in (-6.0, 0.0, 7.5, 14.0):
        c_out, n_out = mix_at_snr(clean, noise, target_snr)
        resid = n_out - c_out
        emp_snr = 10.0 * np.log10(np.mean(c_out ** 2) / (np.mean(resid ** 2) + 1e-12))
        assert abs(emp_snr - target_snr) < 0.05, f"SNR error: {emp_snr} vs {target_snr}"
        assert max(float(np.max(np.abs(c_out))), float(np.max(np.abs(n_out)))) <= 0.9901
    print("[PASS] test_mix_at_snr_accuracy")


def test_dynamic_dataset_and_leakage_guards():
    manifest = DATASET_MANIFESTS["pvqd"]
    # Must refuse cv or tt
    for bad_split in ("cv", "tt"):
        try:
            DynamicPVQDDataset(manifest, split=bad_split, preload_speech=False, preload_noise=False)
            raise AssertionError(f"Should have refused split={bad_split}")
        except ValueError:
            pass

    ds = DynamicPVQDDataset(
        manifest,
        split="tr",
        segment_size=32000,
        p_static=0.0,
        max_files=4,
        preload_speech=True,
        preload_noise=False,
    )
    cv_rows = load_manifest_rows(manifest, "cv")
    tt_rows = load_manifest_rows(manifest, "tt")
    assert_speaker_disjoint(ds.rows, cv_rows, "tr", "cv")
    assert_speaker_disjoint(ds.rows, tt_rows, "tr", "tt")

    random.seed(11)
    a = ds[0]
    b = ds[0]
    assert a["is_dynamic"] == 1 and b["is_dynamic"] == 1
    assert not torch.allclose(a["noisy"], b["noisy"]), "Dynamic samples should differ across draws"
    vl = a["valid_len"]
    rms_active = float(a["noisy"][:vl].pow(2).mean().sqrt())
    assert abs(rms_active - 1.0) < 1e-4, f"Expected unit RMS on active region, got {rms_active}"
    if vl < 32000:
        assert float(a["noisy"][vl:].abs().max()) == 0.0
    print(
        f"[PASS] test_dynamic_dataset_and_leakage_guards "
        f"(draw1={a['noise_type']}@{a['snr_db']:.1f}dB, draw2={b['noise_type']}@{b['snr_db']:.1f}dB)"
    )


def test_linear_specmix_consistency():
    torch.manual_seed(5)
    random.seed(5)
    clean = torch.randn(4, 16000)
    vl = torch.tensor([12000, 16000, 14000, 15000])
    for i in range(4):
        clean[i, vl[i] :] = 0.0

    # Linearity check: when noisy == clean (0 noise), SpecMix must yield clean_mix == noisy_mix
    c_mix, n_mix, vl_out = apply_batch_specmix(
        clean, clean.clone(), vl, p_specmix=1.0
    )
    assert torch.equal(vl_out, vl)
    err = (c_mix - n_mix).abs().max().item()
    assert err < 1e-5, f"SpecMix broke linearity when noisy==clean: max_err={err}"
    for i in range(4):
        if vl[i] < 16000:
            assert float(c_mix[i, vl[i] :].abs().max()) == 0.0
            assert float(n_mix[i, vl[i] :].abs().max()) == 0.0
        rms_n = float(n_mix[i, : vl[i]].pow(2).mean().sqrt())
        assert abs(rms_n - 1.0) < 1e-4

    # With actual noise: output must differ from original and stay finite
    noisy = clean + 0.3 * torch.randn_like(clean)
    for i in range(4):
        noisy[i, vl[i] :] = 0.0
    c_mix2, n_mix2, _ = apply_batch_specmix(clean, noisy, vl, p_specmix=1.0)
    assert torch.isfinite(c_mix2).all() and torch.isfinite(n_mix2).all()
    assert not torch.allclose(c_mix2, clean)
    print(f"[PASS] test_linear_specmix_consistency (noiseless_err={err:.2e})")


def test_stage2_one_step_training():
    random.seed(42)
    torch.manual_seed(42)
    ds = DynamicPVQDDataset(
        DATASET_MANIFESTS["pvqd"],
        split="tr",
        segment_size=8000,
        p_static=0.0,
        max_files=2,
        preload_speech=True,
        preload_noise=False,
    )
    it0, it1 = ds[0], ds[1]
    clean = torch.stack([it0["clean"], it1["clean"]], dim=0)
    noisy = torch.stack([it0["noisy"], it1["noisy"]], dim=0)
    vl = torch.tensor([it0["valid_len"], it1["valid_len"]])
    clean, noisy, vl = apply_batch_specmix(clean, noisy, vl, p_specmix=1.0)
    batch = {"clean": clean, "noisy": noisy, "valid_len": vl}

    for mode, use_mg in (("S2-A (Dynamic+SpecMix, Gen)", False), ("S2-B (Dynamic+SpecMix, MetricGAN)", True)):
        model, h, _ = load_mpsenet("dns", device="cpu", strict=True)
        model.train()
        w_before = model.mask_decoder.lsigmoid.slope.detach().clone()
        disc = MetricDiscriminator() if use_mg else None
        optim_g = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optim_d = torch.optim.AdamW(disc.parameters(), lr=1e-4) if disc is not None else None
        criterion = CompositeSELoss(w_sisdr=0.05)

        stats = train_one_step(
            generator=model,
            discriminator=disc,
            optim_g=optim_g,
            optim_d=optim_d,
            criterion=criterion,
            batch=batch,
            h=h,
            device=torch.device("cpu"),
            use_metricgan=use_mg,
            w_metric_active=0.05 if use_mg else 0.0,
            grad_clip=5.0,
            pesq_jobs=1,
            use_bf16=True,
        )
        delta = float((model.mask_decoder.lsigmoid.slope.detach() - w_before).abs().max().item())
        assert np.isfinite(stats["loss_gen"]) and delta > 0.0
        print(
            f"[PASS] {mode}: loss_g={stats['loss_gen']:.4f} | "
            f"batch_sdr={stats['batch_sisdr_db']:.2f}dB | param_delta={delta:.2e}"
        )


if __name__ == "__main__":
    test_tr_noise_sessions_strict_disjointness()
    test_mix_at_snr_accuracy()
    test_dynamic_dataset_and_leakage_guards()
    test_linear_specmix_consistency()
    test_stage2_one_step_training()
    print("\nALL STAGE 2 UNIT TESTS PASSED!")
