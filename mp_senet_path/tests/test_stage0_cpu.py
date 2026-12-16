"""
Stage 0 lightweight CPU unit tests (run with OMP_NUM_THREADS=1 on login node or on GPU node):
  1. Exact STFT -> iSTFT round-trip & exact sample alignment T_orig for odd/non-multiple lengths.
  2. RMS normalize + inverse scaling round-trip & near-zero silence safety.
  3. Official `g_best_vb` and `g_best_dns` strict checkpoint loading.
  4. Numerical equivalence (amp/wav < 1e-4, complex < 1e-3 max abs diff; float32 CPU noise) between our axis-matched `batch_first=True`
     MPNet and verbatim official `external/MP-SENet/models/model.py` MPNet at B=1.
  5. Zero cross-batch leakage at B=2 (sample 0 output identical regardless of sample 1).
  6. End-to-end whole-utterance `enhance_waveform` on a real PVQD-tt sample (finite, exact length).
"""

import csv
import importlib.util
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_utils import (
    mag_pha_istft,
    mag_pha_stft,
    pad_to_hop_multiple,
    read_wav_16k,
    rms_normalize,
)
from src.model_wrapper import (
    count_parameters,
    enhance_waveform,
    load_mpsenet,
)
from src.paths import DATASET_MANIFESTS, EXTERNAL_MPSENET_DIR, OFFICIAL_CKPTS


def test_stft_and_length_alignment():
    torch.manual_seed(0)
    for t_orig in (13123, 16000, 30743, 32000, 48001):
        wav = torch.randn(1, t_orig)
        wav_pad, orig_len = pad_to_hop_multiple(wav, hop_size=100)
        assert orig_len == t_orig
        assert wav_pad.shape[-1] % 100 == 0
        mag, pha, _ = mag_pha_stft(wav_pad, n_fft=400, hop_size=100, win_size=400, compress_factor=0.3)
        rec = mag_pha_istft(
            mag, pha, n_fft=400, hop_size=100, win_size=400, compress_factor=0.3, length=wav_pad.shape[-1]
        )[..., :t_orig]
        assert rec.shape == wav.shape
        err = (rec - wav).abs().max().item()
        assert err < 1e-4, f"STFT->iSTFT error too high for T={t_orig}: {err}"
    print("[PASS] test_stft_and_length_alignment")


def test_rms_normalize_roundtrip():
    torch.manual_seed(1)
    noisy = 0.05 * torch.randn(19234)
    clean = 0.03 * torch.randn(19234)
    n_norm, c_norm, nf = rms_normalize(noisy, clean)
    assert abs(float(n_norm.pow(2).mean().sqrt()) - 1.0) < 1e-5
    assert (n_norm / nf - noisy).abs().max().item() < 1e-6
    assert (c_norm / nf - clean).abs().max().item() < 1e-6
    # Near-silent safety
    zero_norm, zero_nf = rms_normalize(torch.zeros(1000))
    assert torch.isfinite(zero_norm).all() and torch.isfinite(zero_nf).all()
    print("[PASS] test_rms_normalize_roundtrip")


def _load_official_mpnet(ckpt_path: Path, h):
    """Import verbatim official external/MP-SENet/models/model.py cleanly."""
    ext_dir = str(EXTERNAL_MPSENET_DIR)
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    spec = importlib.util.spec_from_file_location(
        "official_mpsenet_model", str(EXTERNAL_MPSENET_DIR / "models" / "model.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    official = mod.MPNet(h)
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["generator"]
    official.load_state_dict(sd, strict=True)
    official.eval()
    return official


def test_official_ckpt_equivalence_and_batch_independence():
    for name, ckpt_path in OFFICIAL_CKPTS.items():
        model, h, _ = load_mpsenet(ckpt_path, device="cpu", strict=True)
        model.eval()
        total_p, _ = count_parameters(model)
        assert 2_000_000 < total_p < 2_600_000, f"Unexpected param count: {total_p}"

        # 1) Compare against verbatim official MPNet at B=1
        official = _load_official_mpnet(ckpt_path, h)
        torch.manual_seed(42)
        wav = torch.randn(1, 8000)
        amp, pha, _ = mag_pha_stft(wav, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        with torch.no_grad():
            a1, p1, c1 = model(amp, pha)
            a0, p0, c0 = official(amp, pha)
        diff_a = (a1 - a0).abs().max().item()
        diff_c = (c1 - c0).abs().max().item()
        wav1 = mag_pha_istft(a1, p1, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        wav0 = mag_pha_istft(a0, p0, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        diff_w = (wav1 - wav0).abs().max().item()
        assert diff_a < 1e-4 and diff_c < 1e-3 and diff_w < 1e-4, (
            f"[{name}] mismatch vs official MPNet at B=1: "
            f"diff_a={diff_a}, diff_c={diff_c}, diff_w={diff_w}"
        )

        # 2) Verify zero cross-batch leakage at B=2
        wav2 = torch.cat([wav, 3.0 * torch.randn(1, 8000)], dim=0)
        amp2, pha2, _ = mag_pha_stft(wav2, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
        with torch.no_grad():
            a2, p2, c2 = model(amp2, pha2)
        batch_diff_a = (a2[0:1] - a1).abs().max().item()
        batch_diff_c = (c2[0:1] - c1).abs().max().item()
        assert batch_diff_a < 1e-4 and batch_diff_c < 1e-3, (
            f"[{name}] cross-batch leakage detected: {batch_diff_a}, {batch_diff_c}"
        )
        print(
            f"[PASS] {name}: params={total_p/1e6:.3f}M | "
            f"vs_official_B1(amp={diff_a:.2e}, com={diff_c:.2e}, wav={diff_w:.2e}) | "
            f"batch_leak(amp={batch_diff_a:.2e}, com={batch_diff_c:.2e})"
        )


def test_real_pvqd_utterance_inference():
    with DATASET_MANIFESTS["pvqd"].open("r", newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["split"] == "tt")
    noisy = read_wav_16k(row["noisy_path"])
    model, h, _ = load_mpsenet("dns", device="cpu")
    model.eval()
    est = enhance_waveform(model, torch.from_numpy(noisy), h, device="cpu")
    assert est.shape[0] == noisy.shape[0], f"Length mismatch: {est.shape[0]} vs {noisy.shape[0]}"
    assert torch.isfinite(est).all()
    assert float(est.abs().max()) > 1e-4
    print(
        f"[PASS] test_real_pvqd_utterance_inference ({row['filename']}, "
        f"len={noisy.shape[0]}, peak={float(est.abs().max()):.3f})"
    )


if __name__ == "__main__":
    test_stft_and_length_alignment()
    test_rms_normalize_roundtrip()
    test_official_ckpt_equivalence_and_batch_independence()
    test_real_pvqd_utterance_inference()
    print("\nALL STAGE 0 UNIT TESTS PASSED!")
