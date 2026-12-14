"""Build a held-out healthy test set: LibriSpeech test-clean speech + WHAM! tt noise, 16 kHz.

Neither source is seen by any model here (Teacher: WSJ0–CHiME3; students: PVQD–CHiME, VB–DEMAND).
SNR is drawn uniformly from [-6, 14] dB, the range used to build PVQD–CHiME (log_stats.txt).
"""

import argparse
import csv
import io
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import soundfile as sf

RATE = 16000
SNR_RANGE = (-6.0, 14.0)
PER_SPEAKER = 20
MIN_SEC, MAX_SEC = 2.0, 15.0


def load_speech(archive):
    by_speaker = defaultdict(list)
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.name.endswith(".flac"):
                continue
            signal, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32")
            if rate != RATE or signal.ndim != 1:
                raise ValueError(f"Expected mono 16 kHz: {member.name}")
            if MIN_SEC * RATE <= len(signal) <= MAX_SEC * RATE:
                by_speaker[PurePosixPath(member.name).name.split("-")[0]].append((PurePosixPath(member.name).stem, signal))
    return by_speaker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech", type=Path, required=True, help="test-clean.tar.gz")
    parser.add_argument("--wham", type=Path, required=True, help="wham_noise.zip")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=433)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    rng = np.random.default_rng(args.seed)

    speech = load_speech(args.librispeech)
    with ZipFile(args.wham) as archive:
        noise_names = sorted(n for n in archive.namelist() if "/tt/" in n and n.endswith(".wav"))
        if not noise_names:
            raise ValueError("No WHAM! tt noise found")
        noise_pick = {}

        rows = []
        tmp = args.out_dir.with_name(args.out_dir.name + ".partial")
        for label in ("clean", "noisy"):
            (tmp / label).mkdir(parents=True)
        for speaker in sorted(speech):
            items = sorted(speech[speaker], key=lambda item: item[0])
            for index in rng.permutation(len(items))[:PER_SPEAKER]:
                name, clean = items[index]
                for _ in range(300):  # WHAM! tt median 10.7 s, max 22.6 s; utterances go up to 15 s
                    noise_name = noise_names[rng.integers(len(noise_names))]
                    if noise_name not in noise_pick:
                        signal, rate = sf.read(io.BytesIO(archive.read(noise_name)), dtype="float32")
                        if rate != RATE:
                            raise ValueError(f"Expected 16 kHz WHAM! noise: {noise_name}")
                        noise_pick[noise_name] = signal if signal.ndim == 1 else signal[:, 0]
                    noise = noise_pick[noise_name]
                    if len(noise) >= len(clean):
                        break
                else:
                    raise RuntimeError(f"No long enough noise for {name}")
                start = rng.integers(len(noise) - len(clean) + 1)
                noise = noise[start:start + len(clean)].astype(np.float64)
                snr = rng.uniform(*SNR_RANGE)
                scale = np.sqrt(np.sum(clean.astype(np.float64) ** 2) / (np.sum(noise ** 2) * 10 ** (snr / 10)))
                noisy = clean + scale * noise
                peak = np.max(np.abs(noisy))
                gain = 0.99 / peak if peak > 0.99 else 1.0  # same gain on both keeps the reference aligned
                filename = f"{name}_snr={snr:.1f}.wav"
                sf.write(tmp / "clean" / filename, (clean * gain).astype(np.float32), RATE, subtype="FLOAT")
                sf.write(tmp / "noisy" / filename, (noisy * gain).astype(np.float32), RATE, subtype="FLOAT")
                rows.append((filename, speaker, "healthy"))
    with (tmp / "heldout_libri_wham_test.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "speaker_id", "diag_group"))
        writer.writerows(rows)
    tmp.rename(args.out_dir)
    print(f"Held-out LibriSpeech+WHAM!: {len(rows)} pairs, {len(speech)} speakers, SNR U{SNR_RANGE} dB")


if __name__ == "__main__":
    main()
