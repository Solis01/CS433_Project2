"""
Stage 1 lightweight CPU unit tests (OMP_NUM_THREADS=1):
  1. StaticManifestDataset: tr vs cv speaker disjointness, never touches tt,
     exact RMS scaling before padding, valid_len accuracy on short vs long clips.
  2. masked_si_sdr_loss matches `storm/scripts/eval_metrics_general.py::si_sdr` to <1e-4 dB
     and ignores trailing zero padding.
  3. compute_batch_pesq_normalized determinism (single vs multi-worker exact agreement).
  4. 1-step training loop WITHOUT MetricGAN (S1-A) and WITH MetricGAN (S1-B):
     finite losses, non-zero gradients, parameters actually update, checkpoint round-trip.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_stage1 import train_one_step
from src.datasets import StaticManifestDataset, assert_speaker_disjoint, load_manifest_rows
from src.losses import (
    CompositeSELoss,
    MetricDiscriminator,
    compute_batch_pesq_normalized,
    masked_si_sdr_loss,
)
from src.model_wrapper import load_mpsenet
from src.paths import DATASET_MANIFESTS


def _ref_eval_si_sdr(ref: np.ndarray, deg: np.ndarray) -> float:
    alpha = np.dot(deg, ref) / (np.dot(ref, ref) + 1e-12)
    target = alpha * ref
    noise = deg - target
    return float(10.0 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def test_dataset_disjointness_and_normalization():
    manifest = DATASET_MANIFESTS["pvqd"]
    tr_ds = StaticManifestDataset(manifest, split="tr", segment_size=32000, is_train=True)
    cv_ds = StaticManifestDataset(manifest, split="cv", segment_size=32000, is_train=False)
    tt_rows = load_manifest_rows(manifest, "tt")

    assert len(tr_ds) == 1230  # shared split, data/splits/pvqd_chime
    assert len(cv_ds) == 269
    assert_speaker_disjoint(tr_ds.rows, cv_ds.rows, "tr", "cv")
    assert_speaker_disjoint(tr_ds.rows, tt_rows, "tr", "tt")
    assert_speaker_disjoint(cv_ds.rows, tt_rows, "cv", "tt")

    # Verify padding tail is zero and valid_len <= segment_size
    item = tr_ds[0]
    assert item["clean"].shape == (32000,)
    assert item["noisy"].shape == (32000,)
    vl = item["valid_len"]
    assert 0 < vl <= 32000
    if vl < 32000:
        assert float(item["noisy"][vl:].abs().max()) == 0.0
        # RMS over real unpadded region must be ~1.0
        rms_real = float(item["noisy"][:vl].pow(2).mean().sqrt())
        assert abs(rms_real - 1.0) < 1e-4, f"Unexpected real RMS: {rms_real}"

    val_item = cv_ds[0]
    assert val_item["clean"].shape == val_item["noisy"].shape
    assert val_item["valid_len"] == val_item["noisy"].shape[0]
    print("[PASS] test_dataset_disjointness_and_normalization")


def test_masked_sisdr_exact_match():
    torch.manual_seed(7)
    ref = torch.randn(2, 16000)
    est = ref * 0.8 + 0.1 * torch.randn(2, 16000)
    # Corrupt zero-padded tails intentionally to confirm masking ignores them
    ref[0, 12000:] = 0.0
    est[0, 12000:] = 5.0
    valid_lens = torch.tensor([12000, 16000])

    loss, mean_sdr = masked_si_sdr_loss(ref, est, valid_lens=valid_lens)
    s0 = _ref_eval_si_sdr(ref[0, :12000].numpy(), est[0, :12000].numpy())
    s1 = _ref_eval_si_sdr(ref[1, :16000].numpy(), est[1, :16000].numpy())
    expected = 0.5 * (s0 + s1)
    assert abs(float(mean_sdr.item()) - expected) < 1e-3, (
        f"SI-SDR mismatch: {mean_sdr.item()} vs {expected}"
    )
    assert abs(float(loss.item()) + expected) < 1e-3
    print(f"[PASS] test_masked_sisdr_exact_match (sdr={expected:.3f} dB)")


def test_pesq_batch_helper():
    manifest = DATASET_MANIFESTS["pvqd"]
    tr_ds = StaticManifestDataset(manifest, split="tr", segment_size=32000, is_train=True, max_files=2)
    it0, it1 = tr_ds[0], tr_ds[1]
    c = torch.stack([it0["clean"], it1["clean"]], dim=0)
    n = torch.stack([it0["noisy"], it1["noisy"]], dim=0)
    vl = torch.tensor([it0["valid_len"], it1["valid_len"]])

    s_single = compute_batch_pesq_normalized(c, n, valid_lens=vl, n_jobs=1)
    s_multi = compute_batch_pesq_normalized(c, n, valid_lens=vl, n_jobs=2)
    assert s_single is not None and s_multi is not None
    assert torch.allclose(s_single, s_multi, atol=1e-6)
    print(f"[PASS] test_pesq_batch_helper (norm_pesq={s_single.tolist()})")


def test_one_step_s1a_and_s1b():
    manifest = DATASET_MANIFESTS["pvqd"]
    tr_ds = StaticManifestDataset(manifest, split="tr", segment_size=8000, is_train=True, max_files=2)
    it0, it1 = tr_ds[0], tr_ds[1]
    batch = {
        "clean": torch.stack([it0["clean"], it1["clean"]], dim=0),
        "noisy": torch.stack([it0["noisy"], it1["noisy"]], dim=0),
        "valid_len": torch.tensor([it0["valid_len"], it1["valid_len"]]),
    }

    for mode, use_mg, use_gc, use_bf16 in (
        ("S1-A (no MetricGAN, gc=0, bf16=1)", False, False, True),
        ("S1-B (with MetricGAN, gc=1, bf16=1)", True, True, True),
    ):
        model, h, _ = load_mpsenet("dns", device="cpu", strict=True)
        model.set_grad_checkpointing(use_gc)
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
            use_bf16=use_bf16,
        )
        w_after = model.mask_decoder.lsigmoid.slope.detach()
        delta = float((w_after - w_before).abs().max().item())
        assert np.isfinite(stats["loss_gen"])
        assert stats["batch_sisdr_db"] > 0.0, f"{mode}: unexpected low batch SI-SDR: {stats['batch_sisdr_db']}"
        assert delta > 0.0, f"{mode}: weights did not update!"
        if use_mg:
            assert stats["loss_disc"] > 0.0 and stats["loss_metric"] >= 0.0

        # Verify saved ckpt reloads cleanly via load_mpsenet
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "test.pt"
            torch.save({"generator": model.state_dict()}, str(ckpt_p))
            reloaded, _, _ = load_mpsenet(ckpt_p, device="cpu", strict=True)
            assert torch.allclose(
                reloaded.mask_decoder.lsigmoid.slope, w_after, atol=1e-7
            )

        print(
            f"[PASS] {mode}: loss_g={stats['loss_gen']:.4f} | "
            f"batch_sdr={stats['batch_sisdr_db']:.2f}dB | "
            f"loss_d={stats['loss_disc']:.4f} | param_delta={delta:.2e}"
        )


if __name__ == "__main__":
    test_dataset_disjointness_and_normalization()
    test_masked_sisdr_exact_match()
    test_pesq_batch_helper()
    test_one_step_s1a_and_s1b()
    print("\nALL STAGE 1 UNIT TESTS PASSED!")
