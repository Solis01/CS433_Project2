# `mp_senet_path` — Voice-Conditioned MP-SENet (Magnitude-Phase Decoupling + Dynamic CHiME-3 Augmentation + Voice-FiLM)

This module implements **Voice-Conditioned MP-SENet** (`2.26M–2.66M` parameters, roughly `1/10` the size of `NCSN++M`), a lightweight magnitude-phase decoupled speech enhancement architecture tailored for low-resource pathological speech. Evaluated on the shared `seed=433` split under the four official metrics (`ESTOI`, `PESQC2`, `pysepm.fwSNRseg`, `SI-SDR`), it achieves the strongest overall pathological and perceptual scores across all tracks.

## Progressive Architecture & Training Stages

1. **Stage 0 (Zero-shot baseline)**: Fixes the upstream `MP-SENet` `batch_first=False` axis-alignment bug (`src/model_wrapper.py`) for safe batched training/inference and evaluates official `g_best_dns` and `g_best_vb` checkpoints zero-shot on `CS433 test`.
2. **Stage 1 (`S1B`, Pure Architecture Comparison)**: Fine-tunes `g_best_dns` strictly on the static `1,230` `PVQD-CHiME train` pairs with a composite loss (power-compressed magnitude + wrapped phase + complex + `valid_len`-masked time-domain `SI-SDR` + MetricGAN). Using only `2.26M` parameters, it outperforms 27.34M `E1 FT` on pathological speech by **`+0.64 dB` SI-SDR / `+0.65` PESQC2 / `+0.053` ESTOI**.
3. **Stage 2 (`S2B_DynOnly`, Online Dynamic CHiME-3 Augmentation)**: Mixes the same `1,230` clean training utterances online (`SNR ~ U[-6, 14] dB`) strictly with the 9 `tr`-exclusive CHiME-3 `CH5` background noise sessions (zero `cv/tt` noise or speaker leakage), adding **`+0.20 dB`** on pathological speech (`p = 9.8e-20`).
4. **Stage 3B (`Voice-Conditioned MP-SENet`, Clinical 3s Enrollment & Blind FiLM)**: Attaches a 12-channel clinical dysphonia feature branch + dual-stem `VoiceProbe` + zero-initialized bounded `FiLM` (`+399.7k` params, `2.66M` total). A single unified model operates in both **Blind** mode and **Matched 3s Enrollment** mode (using a strictly different sentence from the same speaker, with graceful blind fallback for single-utterance speakers like `PT123`), reaching **`14.38 dB`** overall and **`13.60 dB` SI-SDR / `0.7817` ESTOI / `3.257` PESQC2 / `14.25` fwSSNR** on pathological speech, winning all 8/8 diagnosis categories.

## Directory Layout

```text
mp_senet_path/
├── src/
│   ├── paths.py                   # Portable paths (override via env vars or --manifest)
│   ├── audio_utils.py             # 16 kHz I/O, unit-RMS normalization, zero-delay hop padding
│   ├── model_wrapper.py           # Axis-matched batch_first=True MPNet + BF16/SDPA guards + FiLM hooks
│   ├── datasets.py                # Static manifest dataset with strict speaker-disjoint checks
│   ├── losses.py                  # Composite acoustic loss (valid_len-masked SI-SDR) + MetricGAN
│   ├── dynamic_aug.py             # Online dynamic CHiME-3 tr-only noise mixing
│   ├── voice_probe.py             # 12-dim clinical dysphonia probe + zero-init bounded FiLM
│   └── enroll_dataset.py          # Different-sentence speaker enrollment + single-utt blind fallback
├── scripts/
│   ├── build_cs433_manifest.py    # Generates local pvqd_manifest_cs433.csv from ../data/splits/pvqd_chime/
│   ├── train_stage{1,2,3}.py      # Stage 1 / 2 / 3 training entry points
│   ├── infer_mpsenet.py           # Stage 0 / 1 / 2 whole-utterance inference
│   ├── infer_stage3.py            # Stage 3 Matched / Blind / Mismatched inference
│   └── eval_cs433_official.py     # Official 4-metric evaluator + balanced16 + Bootstrap CIs
├── jobs/                          # EPFL Kuma SLURM scripts (stage{0,1,2,3}_cs433.sbatch, support SMOKE=1)
├── tests/                         # Login-node CPU unit tests (including test_cs433_cpu.py)
├── results/cs433_official/        # Official 4-metric CSVs, balanced16, and Bootstrap CIs
│   ├── summary_report.md          # MP-SENet CS433 summary + paired Bootstrap CIs vs KD baselines
│   ├── summary_pvqd_pathological.csv
│   ├── summary_pvqd_healthy.csv
│   ├── summary_balanced16.csv
│   ├── summary_diag_groups.csv
│   └── paired_ci_summary.csv
├── activate_mpsenet.sh            # Kuma compute-node environment activation script
└── requirements-mpsenet-lock.txt  # Locked Python 3.10 dependency list
```

## Setup & Reproduction

1. **Clone upstream `MP-SENet` backbone and checkpoints** (excluded from Git due to nested `.git` and binary weights):
   ```bash
   cd mp_senet_path
   mkdir -p external
   git clone https://github.com/yxlu-0102/MP-SENet.git external/MP-SENet
   ```
   Ensure `external/MP-SENet/best_ckpt/{config.json,g_best_dns,g_best_vb}` are present.

2. **Create the virtual environment, build the local manifest, and run CPU unit tests**:
   ```bash
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python -r requirements-mpsenet-lock.txt
   .venv/bin/python scripts/build_cs433_manifest.py --pvqd_audio_dir <path/to/pvqd_enh_chime/audio/tt>
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tests/test_cs433_cpu.py
   ```

3. **Submit stages sequentially on EPFL Kuma `mig24gb`** (all jobs support `SMOKE=1`):
   ```bash
   sbatch jobs/stage0_cs433.sbatch          # ~5 min  Zero-shot baselines
   sbatch jobs/stage1_cs433.sbatch          # ~50 min Stage 1 static fine-tuning (can run in parallel with Stage 2)
   sbatch jobs/stage2_cs433.sbatch          # ~75 min Stage 2 pure dynamic CHiME-3 mixing
   sbatch jobs/stage3_cs433.sbatch          # ~55 min Stage 3B Voice-FiLM (depends on Stage 2)
   ```

See [`results/cs433_official/summary_report.md`](results/cs433_official/summary_report.md) and [`../docs/report/ym_report_en.md`](../docs/report/ym_report_en.md) for complete tables and statistical tests.
