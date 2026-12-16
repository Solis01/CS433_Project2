# Track A: fine-tuning and knowledge distillation on the StoRM U-Net

This track starts from the pretrained NCSN++M U-Net of StoRM, used as a direct predictor (no diffusion), and adapts all of its weights to the PVQD training clips. It compares plain fine-tuning with three ways of limiting forgetting: distillation from the frozen original model on patient audio (`E2`), distillation on healthy VBD audio (`E2b`), and an L2 pull towards the pretrained weights (`E1b`). The loss is Eq. (1) of the report. Section 3.1 of the report explains the method, and `docs/report/kd_report_en.md` gives the detailed working notes.

| Run ID | Report name | `train.py` arguments |
|---|---|---|
| `E1` | full fine-tuning | `--alpha 0` |
| `E2` | + distillation on patient audio | `--alpha 0.10`, `0.25` or `0.50` |
| `E2b` | + distillation on healthy audio | `--alpha 0 --beta 1 --healthy-data-dir <VBD train dir>` |
| `E1b` | + weight anchoring (L2-SP) | `--alpha 0 --l2-sp-lambda 2.6847803749176364` (from `calibrate_l2sp.py`) |
| `C1` / `C2` | curriculum (appendix) | E1 / E2b + `--curriculum difficulty_train.csv --pacing 0.4,0.6,0.8,1.0,1.0` |
| `A1` / `A2` | residual recombination (appendix) | E1 / E2b + `--train-list augment.csv --steps-per-epoch 308` |

Every run uses Adam with learning rate 1e-5, batch size 4, 5 epochs, EMA 0.99, and seeds 433, 434 and 435 (these are the script defaults, except the seed).

## Environment

Use the StoRM environment ([`../requirements-kuma-lock.txt`](../requirements-kuma-lock.txt), Python 3.8). The scripts import StoRM from [`../storm/`](../storm/). Install the three metric packages (`pesqc2`, `pystoi`, `pysepm`, versions in [`../requirements-eval.txt`](../requirements-eval.txt)) into a separate folder, for example with `pip install --target eval-libs ...`, and add that folder to `PYTHONPATH` when you run `evaluate.py`. Set `STORM_NATIVE_OPS=1` so that the U-Net uses its pure-PyTorch operators and needs no CUDA compilation.

The SLURM wrappers in `slurm/` only forward their arguments to the Python scripts. They need two variables: `P2_CODE_DIR`, the root of this repository, and `P2_PYTHON`, the Python of the StoRM environment.

## Steps

The commands below run from the repository root. `$DATA` is where you keep the prepared audio, and `$CKPT` is the pretrained `wsj0_chime3_ncsnppm.ckpt` (see the root README).

**1. Data.**

```bash
# PVQD-CHiME: the split CSVs are already in data/splits/pvqd_chime (regenerate with make_pvqd_split.py)
python scripts/data/prepare_training_data.py --audio-dir <pvqd_enh_chime/audio/tt> \
    --split-dir data/splits/pvqd_chime --out-dir $DATA/pvqd               # -> tr/ cv/ tt/ (symlinks)
# VoiceBank-DEMAND, 16 kHz: 26 training speakers (healthy audio for E2b) and p226/p287 (validation)
python scripts/data/prepare_voicebank_train.py --archives <dir with *_trainset_28spk_wav.zip> --out-dir $DATA/vb-train
# VoiceBank-DEMAND test (824 clips, p232/p257)
python scripts/data/prepare_voicebank_test.py  --archives <dir with *_testset_wav.zip> --out-dir $DATA/vb-test
# Held-out healthy set: LibriSpeech test-clean + WHAM! test noise, SNR ~ U[-6, 14] dB (appendix)
python scripts/data/prepare_heldout_libri_wham.py --librispeech test-clean.tar.gz --wham wham_noise.zip --out-dir $DATA/heldout
```

**2. Score the pretrained model (E0) on validation.** This summary is the reference for checkpoint selection.

```bash
python scripts/evaluate.py --split val --data-dir $DATA/pvqd --split-dir data/splits/pvqd_chime \
    --checkpoint $CKPT --weights ema --out-dir runs/e0-val
```

**3. Train.** Example for E2b with seed 433:

```bash
python scripts/train.py --data-dir $DATA/pvqd --checkpoint $CKPT --run-dir runs/e2b-seed433 \
    --alpha 0 --beta 1 --healthy-data-dir $DATA/vb-train --seed 433
```

Every epoch is saved as `runs/<run>/checkpoints/epoch-00N.ckpt`, and each checkpoint contains both raw and EMA weights. `--smoke` runs a short check: at most 10 training batches and 1 validation batch.

**4. Select a checkpoint on validation.** All 5 epochs are scored, with both raw and EMA weights. The script keeps the checkpoint with the highest patient SI-SDR among those whose healthy SI-SDR drops by at most 0.5 dB relative to E0. It writes the choice to `selection.json`.

```bash
python scripts/evaluate.py --split val --data-dir $DATA/pvqd --split-dir data/splits/pvqd_chime \
    --checkpoint-dir runs/e2b-seed433/checkpoints --expect-checkpoints 5 --weights both --selection-metrics \
    --baseline-summary runs/e0-val/*/summary.json --out-dir runs/e2b-seed433-val
```

**5. Score the selected checkpoint on the test sets.** Use the `selected` checkpoint and the `selected_weights` from `selection.json`:

```bash
CK=...; W=...   # from runs/e2b-seed433-val/selection.json
python scripts/evaluate.py --split test --data-dir $DATA/pvqd --split-dir data/splits/pvqd_chime \
    --checkpoint $CK --weights $W --out-dir runs/test/e2b-seed433                                 # PVQD test
python scripts/evaluate.py --split test --external-test-manifest $DATA/vb-test/voicebank_demand_test.csv \
    --data-dir $DATA/vb-test --checkpoint $CK --weights $W --out-dir runs/vb/e2b-seed433           # VBD test
python scripts/evaluate.py --split test --external-test-manifest $DATA/heldout/heldout_libri_wham_test.csv \
    --data-dir $DATA/heldout --checkpoint $CK --weights $W --out-dir runs/heldout/e2b-seed433      # Libri+WHAM!
```

`slurm/submit_curriculum.sh` and `slurm/submit_augment.sh` run steps 3–5 for the curriculum and augmentation runs as chains of SLURM jobs. They are the most complete record of how we launched the jobs on Kuma.

**6. Tables.** The summary scripts read the folders written above. Our own outputs are in [`../results/kuma/`](../results/kuma/README.md).

| Script | Produces |
|---|---|
| `report_validation.py <batch dirs>` | validation summary and checkpoint selection of each seed |
| `report_test.py <test dir> <E0 test dir>` | PVQD test table (mean over 3 seeds, speaker-level bootstrap CIs) |
| `report_voicebank.py <vb dir>` | VBD test table and change relative to E0 |
| `report_curriculum.py`, `report_augment.py` | appendix tables (run from `results/kuma/`) |
| `analysis/balanced16.py` | the gender-balanced 16-speaker subset and its scores (`results/analysis/balanced16/`) |

## Helper scripts

| Script | Purpose |
|---|---|
| `data/make_pvqd_split.py` | builds the shared speaker-disjoint split (seed 433) |
| `data/make_difficulty.py` | per-clip difficulty from E0 scores, for the curriculum (C1/C2) |
| `data/make_augment.py`, `data/augment_stats.py` | extra training mixtures from PVQD noise residuals (A1/A2) and their checks |
| `calibrate_l2sp.py` | chooses the L2-SP weight so that its penalty matches the E2 distillation term after one epoch |
| `record_sampler.py` | logs the training sample order; we used it to check that code changes did not change E1 training |
