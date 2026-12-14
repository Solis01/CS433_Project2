"""Build the fixed PVQD-CHiME speaker split as a StoRM data directory."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory


SPLITS = {"train": ("tr", 1230), "val": ("cv", 269), "test": ("tt", 264)}


def read_split(path):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"Empty split: {path}")
    seen = set()
    for row in rows:
        name = row["filename"]
        if not name or Path(name).name != name or Path(name).suffix != ".wav":
            raise ValueError(f"Invalid WAV filename in {path}: {name!r}")
        if name in seen or not row["speaker_id"] or not row["diag_group"]:
            raise ValueError(f"Duplicate filename or missing metadata in {path}: {name}")
        seen.add(name)
    return rows


def prepare(audio_dir, split_dir, output):
    audio_dir = audio_dir.resolve(strict=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new prepared data directory: {output}")

    files_by_split = {}
    seen_speakers, seen_files = set(), set()
    for split, (folder, expected) in SPLITS.items():
        rows = read_split(split_dir / f"pvqd_chime_{split}.csv")
        names = {row["filename"] for row in rows}
        speakers = {row["speaker_id"] for row in rows}
        if len(names) != expected:
            raise ValueError(f"{split}: expected {expected} filenames, got {len(names)}")
        if seen_speakers & speakers or seen_files & names:
            raise ValueError(f"{split}: a speaker or file appears in another split")
        seen_speakers.update(speakers)
        seen_files.update(names)
        files_by_split[folder] = sorted(names)

    for signal in ("clean", "noisy"):
        for name in sorted(seen_files):
            if not (audio_dir / signal / name).is_file():
                raise FileNotFoundError(audio_dir / signal / name)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".pvqd-") as temp:
        prepared = Path(temp) / "prepared"
        for folder, names in files_by_split.items():
            for signal in ("clean", "noisy"):
                target = prepared / folder / signal
                target.mkdir(parents=True)
                for name in names:
                    (target / name).symlink_to(audio_dir / signal / name)
        prepared.rename(output)

    for folder, names in files_by_split.items():
        print(f"{folder}: {len(names)} clean/noisy pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True, help="Original tt directory")
    parser.add_argument("--split-dir", type=Path, required=True, help="Directory containing the three official CSVs")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for tr, cv and tt symlinks")
    args = parser.parse_args()
    prepare(args.audio_dir, args.split_dir, args.out_dir)


if __name__ == "__main__":
    main()
