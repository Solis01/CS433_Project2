"""Stage the official VoiceBank–DEMAND test ZIPs and write a paired manifest."""

import argparse
from collections import Counter
import csv
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from wave import open as open_wave
from zipfile import ZipFile


EXPECTED = {"p232": 393, "p257": 431}


def wav_members(archive):
    names = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or "__MACOSX" in path.parts or path.suffix != ".wav":
            continue
        name = path.name
        if name in names:
            raise ValueError(f"Duplicate WAV filename: {name}")
        names[name] = member
    return names


def prepare(archives, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archives / "clean_testset_wav.zip") as clean, ZipFile(archives / "noisy_testset_wav.zip") as noisy:
        clean_files, noisy_files = wav_members(clean), wav_members(noisy)
        if clean_files.keys() != noisy_files.keys():
            raise ValueError("The official archives contain different clean/noisy filenames.")
        counts = Counter(name.split("_", 1)[0] for name in clean_files)
        if counts != EXPECTED:
            raise ValueError(f"Unexpected official test speaker counts: {counts}")
        with TemporaryDirectory(dir=output.parent, prefix=".voicebank-") as staging:
            root = Path(staging) / "dataset"
            for label, archive, members in (("clean", clean, clean_files), ("noisy", noisy, noisy_files)):
                target = root / label
                target.mkdir(parents=True)
                for name, member in members.items():
                    with archive.open(member) as source, (target / name).open("xb") as destination:
                        copyfileobj(source, destination)
            for name in clean_files:
                with open_wave(str(root / "clean" / name)) as ref, open_wave(str(root / "noisy" / name)) as mix:
                    if (ref.getnchannels(), mix.getnchannels(), ref.getframerate(), mix.getframerate()) != (1, 1, 48000, 48000):
                        raise ValueError(f"Expected mono 48 kHz audio: {name}")
                    if not ref.getnframes() or ref.getnframes() != mix.getnframes():
                        raise ValueError(f"Mismatched clean/noisy waveform length: {name}")
            with (root / "voicebank_demand_test.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("filename", "speaker_id", "diag_group"))
                for name in sorted(clean_files):
                    writer.writerow((name, name.split("_", 1)[0], "healthy"))
            root.rename(output)
    print(f"VoiceBank–DEMAND test: {sum(counts.values())} paired WAVs, {dict(sorted(counts.items()))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.out_dir)


if __name__ == "__main__":
    main()
