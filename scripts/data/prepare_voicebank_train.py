"""Stage VoiceBank–DEMAND 28-speaker train at 16 kHz as StoRM tr/ (E2b input) and cv/ (held-out VB dev)."""

import argparse
import csv
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEV_SPEAKERS = {"p226", "p287"}  # fixed before any E2b run; never used for training
EXPECTED_SPEAKERS = 28
EXPECTED_FILES = 11572


def wav_members(archive):
    names = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or "__MACOSX" in path.parts or path.suffix != ".wav":
            continue
        if path.name in names:
            raise ValueError(f"Duplicate WAV filename: {path.name}")
        names[path.name] = member
    return names


def read_16k(archive, member):
    with archive.open(member) as source:
        signal, rate = sf.read(source, dtype="float32")
    if signal.ndim != 1 or rate != 48000 or not signal.size:
        raise ValueError(f"Expected nonempty mono 48 kHz audio: {member.filename}")
    # Same resampler as scripts/evaluate.py uses for the VB test set.
    return resample_poly(signal, 1, 3).astype(np.float32, copy=False)


def prepare(archives, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archives / "clean_trainset_28spk_wav.zip") as clean, \
            ZipFile(archives / "noisy_trainset_28spk_wav.zip") as noisy:
        clean_files, noisy_files = wav_members(clean), wav_members(noisy)
        if clean_files.keys() != noisy_files.keys():
            raise ValueError("Clean/noisy archives contain different filenames.")
        speakers = {name.split("_", 1)[0] for name in clean_files}
        if len(clean_files) != EXPECTED_FILES or len(speakers) != EXPECTED_SPEAKERS or not DEV_SPEAKERS <= speakers:
            raise ValueError(f"Unexpected archive content: {len(clean_files)} files, {len(speakers)} speakers")
        with TemporaryDirectory(dir=output.parent, prefix=".voicebank-train-") as staging:
            root = Path(staging) / "dataset"
            rows = []
            for name in sorted(clean_files):
                speaker = name.split("_", 1)[0]
                subset = "cv" if speaker in DEV_SPEAKERS else "tr"
                x, y = read_16k(clean, clean_files[name]), read_16k(noisy, noisy_files[name])
                if x.shape != y.shape:
                    raise ValueError(f"Mismatched clean/noisy length: {name}")
                for label, signal in (("clean", x), ("noisy", y)):
                    target = root / subset / label
                    target.mkdir(parents=True, exist_ok=True)
                    sf.write(target / name, signal, 16000, subtype="FLOAT")
                if subset == "cv":
                    rows.append((name, speaker, "healthy"))
            with (root / "voicebank_demand_dev.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("filename", "speaker_id", "diag_group"))
                writer.writerows(rows)
            root.rename(output)
    train = len(clean_files) - len(rows)
    print(f"VoiceBank–DEMAND train: tr {train} pairs ({EXPECTED_SPEAKERS - len(DEV_SPEAKERS)} speakers), "
          f"cv {len(rows)} pairs ({sorted(DEV_SPEAKERS)}), 16 kHz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.out_dir)


if __name__ == "__main__":
    main()
