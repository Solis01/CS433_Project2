# PVQD-CHiME Speaker-Disjoint Split (`seed=433`)

Shared train/val/test split over all 1,763 PVQD-CHiME utterances (296 speakers) mixed once with CHiME-3 noise (`BUS`, `CAF`, `PED`, `STR`) at `SNR ~ U[-6, 14] dB` (`16 kHz` mono WAV). Clean and noisy folders share identical filenames, so the same split CSVs apply to both. VoiceBank-DEMAND uses its standard official split.

## Splitting Rules

- **Speaker-disjoint**: Each speaker appears in strictly one split (verified by assertions in `scripts/data/make_pvqd_split.py`).
- **Stratified allocation**: Fixed `seed=433` (~70% / 15% / 15% by speaker), stratified by `diag_group x gender` with at least 1 speaker per diagnosis group in `test`.
- **Healthy definition**: Speaker ID starting with `BL`, or `Diagnosis == "N"` in `Demographics.xlsx`. `"Y"` denotes pathological without a specific subtype label.
- **Mixed diagnoses**: Composite labels (e.g., `"Atrophy, MTD"`) are assigned to the primary listed group while preserving the full string in `diagnosis`.

## Split Summary

| Split | Speakers | Utterances | Gender (F / M) |
|---|---:|---:|---:|
| `train` | 206 | 1,230 | 138 / 68 |
| `val` | 45 | 269 | 28 / 17 |
| `test` | 45 | 264 | 29 / 16 |

See `split_summary.txt` for the full breakdown by `diag_group`. Note that `other_disorder` has only 1 speaker (1 utterance) in `test`, so per-group metrics for that category have limited statistical power.

## Files

- `pvqd_chime_{train,val,test}.csv`: `filename, speaker_id, diagnosis, diag_group, gender`
- `pvqd_speakers_split.csv`: Per-speaker split assignment, gender, age, and diagnosis
- `split_summary.txt`: Aggregate counts by diagnosis group and gender
- `clean_file_list.txt`: Reference list of the 1,763 clean/noisy filenames

## Reproduction

```bash
python scripts/data/make_pvqd_split.py \
    --demographics <path/to/Demographics.xlsx> \
    --audio_dir <path/to/pvqd_enh_chime/audio/tt/clean> \
    --out_dir data/splits/pvqd_chime
```
