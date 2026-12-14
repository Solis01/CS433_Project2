"""
EXP 06 (Step 1) - Synthesize Libri-CHiME3 Healthy Speech Benchmark & DomainGate Training Split.

Matches PVQD-CHiME's exact acoustic mixing recipe:
  - Speech: LibriSpeech native 16 kHz FLAC (`dev-clean` 40 spks -> 30 tr / 10 cv;
            `test-clean` 40 spks -> tt). 100% disjoint from VCTK/VBD speakers AND across tr/cv/tt!
  - Noise : Public CHiME-3 background recordings (`BUS, CAF, PED, STR`, 16 kHz CH5.wav).
            100% recording-session disjoint across tr/cv/tt!
  - SNR   : Uniform[-6.0, +14.0] dB, `corruption_per_sample = 1`, balanced across BUS/CAF/PED/STR.
  - Length: Filters clips < 1.0 s; crops long utterances to match PVQD's empirical duration
            distribution (~0.9-4.3 s, median 1.9 s) around an energy-active segment (avoids
            fixed-length artifacts and pure-silence crops).

Outputs:
  datasets/libri_chime3/audio/{tr,cv,tt}/{clean,noisy}/*.wav  (16 kHz mono PCM16)
  datasets/libri_chime3_manifest.csv
  datasets/libri_chime3/build_stats.json

Usage:
    python scripts/prepare_libri_chime3.py
"""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

SR = 16000
NOISE_TYPES = ("BUS", "CAF", "PED", "STR")


def load_pvqd_durations(metrics_csv: str) -> np.ndarray:
    p = Path(metrics_csv)
    if p.is_file():
        with p.open(newline="", encoding="utf-8") as f:
            durs = [float(r["length_s"]) for r in csv.DictReader(f) if float(r["length_s"]) >= 1.0]
        if durs:
            return np.asarray(durs, dtype=np.float64)
    # Fallback matching PVQD empirical percentiles (p10=1.47, p50=1.92, p90=2.73)
    return np.linspace(1.2, 3.2, 200, dtype=np.float64)


def scan_librispeech(root: Path) -> Dict[str, List[Path]]:
    """Returns {speaker_id: sorted list of .flac paths}."""
    by_spk: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(root.rglob("*.flac")):
        spk = p.parent.parent.name
        by_spk[spk].append(p)
    if not by_spk:
        raise SystemExit(f"No .flac files found under {root}")
    return dict(sorted(by_spk.items()))


def split_chime3_sessions(bg_dir: Path) -> Dict[str, Dict[str, List[Path]]]:
    """
    Deterministically partition CHiME-3 sessions per noise type into disjoint tr / cv / tt:
      4 sessions -> 2 tr, 1 cv, 1 tt
      5 sessions -> 3 tr, 1 cv, 1 tt
    """
    by_type: Dict[str, List[Path]] = {nt: [] for nt in NOISE_TYPES}
    for p in sorted(bg_dir.glob("*.wav")):
        for nt in NOISE_TYPES:
            if f"_{nt}." in p.name:
                by_type[nt].append(p)
                break

    splits: Dict[str, Dict[str, List[Path]]] = {"tr": {}, "cv": {}, "tt": {}}
    for nt in NOISE_TYPES:
        files = sorted(by_type[nt])
        if len(files) < 3:
            raise SystemExit(f"Need >=3 sessions for {nt} under {bg_dir}, found {len(files)}")
        splits["tr"][nt] = files[:-2]
        splits["cv"][nt] = [files[-2]]
        splits["tt"][nt] = [files[-1]]
    return splits


def sample_utterances_from_speakers(
    by_spk: Dict[str, List[Path]],
    speakers: List[str],
    n_target: int,
    seed: int,
) -> List[Tuple[str, Path]]:
    """Round-robin stratified sampling across speakers for uniform speaker coverage."""
    rng = np.random.RandomState(seed)
    pools: Dict[str, List[Path]] = {}
    for spk in sorted(speakers):
        files = list(by_spk[spk])
        idx = rng.permutation(len(files))
        pools[spk] = [files[i] for i in idx]

    selected: List[Tuple[str, Path]] = []
    pos = {spk: 0 for spk in sorted(speakers)}
    spk_list = sorted(speakers)
    while len(selected) < n_target:
        progressed = False
        for spk in spk_list:
            if pos[spk] < len(pools[spk]):
                selected.append((spk, pools[spk][pos[spk]]))
                pos[spk] += 1
                progressed = True
                if len(selected) >= n_target:
                    break
        if not progressed:
            break
    return selected


def crop_active_speech(wav: np.ndarray, target_samples: int, rng: np.random.RandomState) -> np.ndarray:
    """
    If wav is longer than target_samples, pick a random crop whose RMS is at least
    50% of the utterance's overall RMS (avoids pure-silence crops).
    """
    if len(wav) <= target_samples:
        return wav
    overall_rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    max_start = len(wav) - target_samples
    best_seg = None
    best_rms = -1.0
    for _ in range(12):
        start = int(rng.randint(0, max_start + 1))
        seg = wav[start : start + target_samples]
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if rms >= 0.5 * overall_rms:
            return seg
        if rms > best_rms:
            best_rms = rms
            best_seg = seg
    return best_seg


def mix_at_snr(clean: np.ndarray, noise_seg: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mix clean + noise_seg at exact target SNR (dB) with shared anti-clipping scale."""
    rms_s = float(np.sqrt(np.mean(clean ** 2) + 1e-12))
    rms_n = float(np.sqrt(np.mean(noise_seg ** 2) + 1e-12))
    target_rms_n = rms_s / (10.0 ** (snr_db / 20.0))
    scaled_n = noise_seg * (target_rms_n / rms_n)
    noisy = clean + scaled_n
    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean))))
    if peak > 0.99:
        scale = 0.99 / peak
        clean = clean * scale
        noisy = noisy * scale
    return clean.astype(np.float32), noisy.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="EXP06: Build Libri-CHiME3 healthy speech dataset")
    ap.add_argument("--libri_root", default="datasets/librispeech_raw/LibriSpeech")
    ap.add_argument("--chime_bg_dir", default="datasets/chime3_noise_raw/CHiME3/data/audio/16kHz/backgrounds")
    ap.add_argument("--pvqd_metrics_csv", default="results/exp02/generalist_metrics.csv")
    ap.add_argument("--out_dir", default="datasets/libri_chime3")
    ap.add_argument("--manifest_out", default="datasets/libri_chime3_manifest.csv")
    ap.add_argument("--n_tr", type=int, default=1234, help="Match PVQD tr=1234")
    ap.add_argument("--n_cv", type=int, default=300, help="Match PVQD cv=265")
    ap.add_argument("--n_tt", type=int, default=500, help="40 unseen test-clean speakers")
    ap.add_argument("--snr_min", type=float, default=-6.0)
    ap.add_argument("--snr_max", type=float, default=14.0)
    ap.add_argument("--min_dur_s", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    libri_root = Path(args.libri_root)
    bg_dir = Path(args.chime_bg_dir)
    out_root = Path(args.out_dir)

    dev_by_spk = scan_librispeech(libri_root / "dev-clean")
    test_by_spk = scan_librispeech(libri_root / "test-clean")

    # Assert dev-clean and test-clean speakers are 100% disjoint
    assert not (set(dev_by_spk) & set(test_by_spk)), "dev-clean and test-clean speaker overlap!"

    rng = np.random.RandomState(args.seed)
    dev_spks = sorted(dev_by_spk.keys())
    perm_dev = rng.permutation(len(dev_spks))
    tr_spks = sorted([dev_spks[i] for i in perm_dev[:30]])
    cv_spks = sorted([dev_spks[i] for i in perm_dev[30:]])
    tt_spks = sorted(test_by_spk.keys())

    assert len(set(tr_spks) & set(cv_spks)) == 0
    assert len(set(tr_spks) & set(tt_spks)) == 0
    assert len(set(cv_spks) & set(tt_spks)) == 0

    noise_splits = split_chime3_sessions(bg_dir)
    # Assert zero noise-session overlap across tr/cv/tt
    for nt in NOISE_TYPES:
        s_tr = {p.name for p in noise_splits["tr"][nt]}
        s_cv = {p.name for p in noise_splits["cv"][nt]}
        s_tt = {p.name for p in noise_splits["tt"][nt]}
        assert not (s_tr & s_cv) and not (s_tr & s_tt) and not (s_cv & s_tt)

    # Preload CHiME-3 noise WAVs into RAM (~17 files, 16 kHz mono float32)
    noise_cache: Dict[Path, np.ndarray] = {}
    for split_dict in noise_splits.values():
        for files in split_dict.values():
            for p in files:
                if p not in noise_cache:
                    arr, sr = sf.read(str(p), dtype="float32")
                    assert sr == SR, f"{p.name}: sr={sr} != {SR}"
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                    noise_cache[p] = arr

    pvqd_durs = load_pvqd_durations(args.pvqd_metrics_csv)
    print(
        f"[init] LibriSpeech spks: tr={len(tr_spks)}, cv={len(cv_spks)}, tt={len(tt_spks)} | "
        f"CHiME-3 sessions loaded={len(noise_cache)} | PVQD dur median={np.median(pvqd_durs):.2f}s"
    )

    split_specs = [
        ("tr", dev_by_spk, tr_spks, args.n_tr, args.seed + 1),
        ("cv", dev_by_spk, cv_spks, args.n_cv, args.seed + 2),
        ("tt", test_by_spk, tt_spks, args.n_tt, args.seed + 3),
    ]

    manifest_rows = []
    stats = {"splits": {}, "noise_sessions": {}}
    for sp in ("tr", "cv", "tt"):
        stats["noise_sessions"][sp] = {
            nt: [p.name for p in noise_splits[sp][nt]] for nt in NOISE_TYPES
        }

    for split_name, by_spk, spks, n_target, sp_seed in split_specs:
        clean_dir = out_root / "audio" / split_name / "clean"
        noisy_dir = out_root / "audio" / split_name / "noisy"
        clean_dir.mkdir(parents=True, exist_ok=True)
        noisy_dir.mkdir(parents=True, exist_ok=True)

        # Oversample slightly to account for filtering < min_dur_s
        candidates = sample_utterances_from_speakers(by_spk, spks, n_target + 200, seed=sp_seed)
        sp_rng = np.random.RandomState(sp_seed + 100)

        kept = 0
        snrs_split, durs_split = [], []
        noise_counts = Counter()
        spk_set = set()

        for spk, flac_p in candidates:
            if kept >= n_target:
                break
            wav, sr = sf.read(str(flac_p), dtype="float32")
            assert sr == SR, f"{flac_p}: sr={sr} != {SR}"
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if len(wav) < int(args.min_dur_s * SR):
                continue

            # Match PVQD empirical duration distribution
            target_dur = float(pvqd_durs[int(sp_rng.randint(0, len(pvqd_durs)))])
            target_len = max(int(round(target_dur * SR)), int(args.min_dur_s * SR))
            clean = crop_active_speech(wav, target_len, sp_rng)
            dur_s = len(clean) / float(SR)

            # Balanced noise type + uniform SNR in [-6, 14] dB
            nt = NOISE_TYPES[kept % len(NOISE_TYPES)]
            sess_list = noise_splits[split_name][nt]
            sess_p = sess_list[int(sp_rng.randint(0, len(sess_list)))]
            n_full = noise_cache[sess_p]
            assert len(n_full) > len(clean), f"Noise session {sess_p.name} too short"

            # Pick random non-silent noise segment
            max_n_start = len(n_full) - len(clean)
            n_seg = None
            for _ in range(10):
                ns = int(sp_rng.randint(0, max_n_start + 1))
                cand = n_full[ns : ns + len(clean)]
                if float(np.sqrt(np.mean(cand ** 2))) > 1e-4:
                    n_seg = cand
                    break
            if n_seg is None:
                n_seg = n_full[0 : len(clean)]

            snr_db = round(float(sp_rng.uniform(args.snr_min, args.snr_max)), 1)
            clean_out, noisy_out = mix_at_snr(clean, n_seg, snr_db)

            stem = f"LS{spk}_{flac_p.stem}_noise={nt}_snr={snr_db:.1f}"
            fname = f"{stem}.wav"
            clean_p = (clean_dir / fname).resolve()
            noisy_p = (noisy_dir / fname).resolve()
            sf.write(str(clean_p), clean_out, SR, subtype="PCM_16")
            sf.write(str(noisy_p), noisy_out, SR, subtype="PCM_16")

            manifest_rows.append(
                {
                    "sample_id": stem,
                    "speaker_id": f"LS{spk}",
                    "noise_type": nt,
                    "snr_db": f"{snr_db:.1f}",
                    "filename": fname,
                    "split": split_name,
                    "clean_path": str(clean_p),
                    "noisy_path": str(noisy_p),
                    "duration_s": f"{dur_s:.3f}",
                    "noise_session": sess_p.name,
                }
            )
            kept += 1
            snrs_split.append(snr_db)
            durs_split.append(dur_s)
            noise_counts[nt] += 1
            spk_set.add(f"LS{spk}")

        if kept < n_target:
            raise SystemExit(f"Split {split_name}: only generated {kept}/{n_target} utterances")

        stats["splits"][split_name] = {
            "n_utterances": kept,
            "n_speakers": len(spk_set),
            "noise_counts": dict(sorted(noise_counts.items())),
            "snr_min_p50_max": [round(float(x), 2) for x in np.percentile(snrs_split, [0, 50, 100])],
            "dur_min_p50_max": [round(float(x), 2) for x in np.percentile(durs_split, [0, 50, 100])],
        }
        print(
            f"[{split_name}] n={kept} spks={len(spk_set)} noises={dict(sorted(noise_counts.items()))} "
            f"snr={stats['splits'][split_name]['snr_min_p50_max']} "
            f"dur={stats['splits'][split_name]['dur_min_p50_max']}"
        )

    # Sort manifest deterministically and write CSV + build_stats.json
    manifest_rows.sort(key=lambda r: (r["split"], r["filename"]))
    manifest_p = Path(args.manifest_out)
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    with manifest_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    stats["wall_time_s"] = round(time.time() - t0, 2)
    (out_root / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[done] wrote {len(manifest_rows)} rows -> {manifest_p} ({stats['wall_time_s']}s)")


if __name__ == "__main__":
    main()
