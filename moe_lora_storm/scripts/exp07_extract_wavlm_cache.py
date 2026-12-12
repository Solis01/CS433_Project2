"""
EXP 07 - Pre-download / Extract Frozen WavLM-Base (Layers 1..6) Utterance Feature Cache.

1) On login node (has internet, no GPU):
       OMP_NUM_THREADS=1 .venv/bin/python scripts/exp07_extract_wavlm_cache.py --download_only
   Downloads `WAVLM_BASE` weights (~380 MB) once into `checkpoints/ssl_cache/`.

2) On compute node (offline, H100 GPU, ~15s):
       python scripts/exp07_extract_wavlm_cache.py
   Extracts frozen WavLM-Base layers 1..6 utterance-level [mean, std] (shape 6 x 1536)
   for every clean and noisy utterance in `datasets/pvqd_manifest.csv` and saves
   `datasets/pvqd_wavlm_l1to6_cache.pt`.
"""

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Dict

import torch
import torchaudio

SR = 16000


def load_wavlm_base(ssl_cache_dir: str, device: torch.device):
    cache_path = Path(ssl_cache_dir).resolve()
    ckpt_dir = cache_path / "hub" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_path)
    torch.hub.set_dir(str(cache_path / "hub"))
    bundle = torchaudio.pipelines.WAVLM_BASE
    model = bundle.get_model(dl_kwargs={"model_dir": str(ckpt_dir)}).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def extract_wavlm_layers_pooled(
    wavlm_model,
    wav: torch.Tensor,
    num_layers: int = 6,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Args:
        wav: (B, T) float32 16 kHz waveform on same device as wavlm_model.
    Returns:
        stats: (B, num_layers, 1536) float32 tensor of [mean, std] per layer.
    """
    feats, _ = wavlm_model.extract_features(wav, num_layers=num_layers)
    layer_stats = []
    for f in feats:
        # f: (B, T_ssl, 768)
        mean = f.mean(dim=1)
        std = torch.sqrt(f.var(dim=1, unbiased=False) + eps)
        layer_stats.append(torch.cat([mean, std], dim=-1))
    return torch.stack(layer_stats, dim=1)


def load_mono_16k(path: Path) -> torch.Tensor:
    y, sr = torchaudio.load(str(path))
    assert sr == SR, f"{path.name}: sr={sr}, expected {SR}"
    if y.size(0) > 1:
        y = y.mean(0, keepdim=True)
    return y.float()


def main():
    ap = argparse.ArgumentParser(description="EXP07: Download/cache frozen WavLM-Base L1-6 features")
    ap.add_argument("--manifest", default="datasets/pvqd_manifest.csv")
    ap.add_argument("--ssl_cache_dir", default="checkpoints/ssl_cache")
    ap.add_argument("--cache_out", default="datasets/pvqd_wavlm_l1to6_cache.pt")
    ap.add_argument("--num_layers", type=int, default=6)
    ap.add_argument("--download_only", action="store_true", help="Only download WAVLM_BASE weights on login node")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.download_only:
        t0 = time.time()
        _ = load_wavlm_base(args.ssl_cache_dir, torch.device("cpu"))
        print(f"[download_only] WAVLM_BASE cached under {Path(args.ssl_cache_dir).resolve()} ({time.time() - t0:.1f}s)")
        return

    cache_out = Path(args.cache_out)
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = sorted(list(csv.DictReader(f)), key=lambda r: (r["split"], r["filename"]))

    if cache_out.is_file() and not args.overwrite:
        existing = torch.load(str(cache_out), map_location="cpu")
        fns = {r["filename"] for r in rows}
        if fns.issubset(set(existing.get("noisy", {}).keys())) and fns.issubset(set(existing.get("clean", {}).keys())):
            print(f"[skip] Complete WavLM cache already exists at {cache_out} (n={len(fns)})")
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[wavlm] Loading WAVLM_BASE from {args.ssl_cache_dir} onto {device}...")
    wavlm = load_wavlm_base(args.ssl_cache_dir, device)

    noisy_dict: Dict[str, torch.Tensor] = {}
    clean_dict: Dict[str, torch.Tensor] = {}
    t0 = time.time()

    for i, r in enumerate(rows, 1):
        fn = r["filename"]
        yn = load_mono_16k(Path(r["noisy_path"])).to(device)
        yc = load_mono_16k(Path(r["clean_path"])).to(device)

        sn = extract_wavlm_layers_pooled(wavlm, yn, num_layers=args.num_layers).squeeze(0).float().cpu()
        sc = extract_wavlm_layers_pooled(wavlm, yc, num_layers=args.num_layers).squeeze(0).float().cpu()
        assert torch.isfinite(sn).all() and torch.isfinite(sc).all(), f"Non-finite WavLM feat on {fn}"
        noisy_dict[fn] = sn
        clean_dict[fn] = sc

        if i % 300 == 0 or i == len(rows):
            print(f"[extract wavlm] {i:4d}/{len(rows)} ({time.time() - t0:.1f}s)")

    cache_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bundle": "WAVLM_BASE",
        "num_layers": int(args.num_layers),
        "feat_dim": 1536,
        "manifest": str(args.manifest),
        "noisy": noisy_dict,
        "clean": clean_dict,
    }
    tmp_out = cache_out.with_name(f".{cache_out.name}.{os.getpid()}.tmp")
    torch.save(payload, str(tmp_out))
    os.replace(str(tmp_out), str(cache_out))
    mb = cache_out.stat().st_size / (1024 * 1024)
    print(f"[done] saved {len(rows)} noisy+clean WavLM caches -> {cache_out} ({mb:.1f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
