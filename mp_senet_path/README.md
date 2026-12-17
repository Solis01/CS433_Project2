# Track C: a compact Conformer (MP-SENet) with voice conditioning

This track adapts MP-SENet, a 2.26M-parameter network built from Conformer blocks. It estimates the magnitude and the phase of the clean spectrogram in two parallel decoders, and it is about a tenth the size of the StoRM U-Net used in Tracks A and B. We start from the public checkpoint pretrained on DNS-2020 data and go through three stages, each adding one change (Section 3.3 of the report):

| Stage | Run | What changes | Report |
|---|---|---|---|
| 0 | `stage0_zeroshot_dns`, `stage0_zeroshot_vb` | pretrained checkpoints, no adaptation (DNS in Table 1, VBD in the appendix) | Table 1, Table 7 |
| 1 | `stage1_s1b_metricgan_sisdr_cs433` | full fine-tuning on the 1,230 PVQD training clips | Table 1 |
| 2 | `stage2_s2b_dynonly_mg_cs433` | + noise re-mixing: clips are mixed again on the fly with the nine CHiME-3 training sessions, and 15% of the fixed mixtures are kept | Table 1 |
| 3B | `stage3_s3b_enroll_film_cs433` | + voice conditioning: a 0.4M-parameter encoder combines the noisy input with a ≈2 s recording of a *different* sentence by the same speaker into a vector that scales and shifts the Conformer features (FiLM) | Table 1, Table 8 |

**Losses.** Stages 1–3 use the MP-SENet losses (magnitude, phase, complex spectrum, STFT consistency and the MetricGAN discriminator, which predicts PESQ) plus a time-domain L1 term and a negative SI-SDR term. The weights are in Appendix B of the report.

**Voice encoder (Stage 3B).** It computes 12 voice-quality features (cepstral peak prominence, sub-band energy ratios, spectral tilt, flatness and flux) and combines them with a small 2D CNN. The FiLM layers start at zero, so training begins from the Stage 2 model. The voice recording is dropped in 25% of training steps, so the same model also runs without one ("blind" mode). The one test speaker with a single clip (`PT123`) always runs blind.

**Interpreting the results.** Fine-tuning this Conformer gives the best patient scores in the report (13.37 dB at Stage 1, 13.60 dB at Stage 3B). We cannot attribute the gain over the U-Net to the architecture alone, because the two models also differ in pretraining data, losses and training schedule. Noise re-mixing adds 0.20 dB. Voice conditioning adds only 0.03 dB, and using the speaker's own recording beats running blind by 0.01 dB, which is too small to matter in practice.

## Code

```text
mp_senet_path/
├── src/
│   ├── model_wrapper.py   loads upstream MP-SENet; fixes its attention-axis (batch_first) bug; FiLM hooks
│   ├── losses.py          training losses (SI-SDR term masked to the true signal length)
│   ├── datasets.py        PVQD manifest dataset with speaker-disjointness checks
│   ├── dynamic_aug.py     noise re-mixing with the CHiME-3 training sessions
│   ├── voice_probe.py     voice-quality features, encoder and FiLM layers (Stage 3B)
│   ├── enroll_dataset.py  picks the ≈2 s recording (32,000 samples) from a different sentence of the same speaker
│   ├── audio_utils.py     16 kHz I/O, RMS normalisation with exact gain restoration
│   └── paths.py           all data paths (can be overridden by environment variables)
├── scripts/
│   ├── build_cs433_manifest.py   PVQD manifest for the shared split (../data/splits/pvqd_chime)
│   ├── train_stage{1,2,3}.py     training
│   ├── infer_mpsenet.py          inference for Stages 0–2
│   ├── infer_stage3.py           inference for Stage 3B (--enroll_mode matched | blind | mismatched)
│   └── eval_cs433_official.py    four metrics and summaries
├── jobs/stage{0,1,2,3}_cs433.sbatch   one SLURM job per stage (train, infer, score); SMOKE=1 for a short check
├── tests/                             CPU tests (no GPU needed)
└── results/cs433_official/            per-clip scores and summaries
```

## Setup

1. **Upstream model and checkpoints.** These are not in git:
   ```bash
   git clone https://github.com/yxlu-0102/MP-SENet.git external/MP-SENet
   git -C external/MP-SENet checkout 89932cf     # the commit we used
   ```
   `external/MP-SENet/best_ckpt/` must contain `config.json`, `g_best_dns` and `g_best_vb`.
2. **Environment.** Use Python 3.10 with [`requirements-mpsenet-lock.txt`](requirements-mpsenet-lock.txt). `activate_mpsenet.sh` loads the Kuma modules and activates `.venv`.
   ```bash
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python -r requirements-mpsenet-lock.txt
   ```
   Scoring uses the metric environment of the root README (`requirements-eval.txt`). The jobs expect it at `../moe_lora_storm/.venv_eval`; set `EVAL_PY` to use another one.
3. **Data.** Track C reuses the data prepared for Track B. The VBD and Libri-CHiME3 manifests, the CHiME-3 backgrounds and the list of the nine CHiME-3 training sessions used for noise re-mixing (`libri_chime3/build_stats.json`) are read from `../moe_lora_storm/datasets/` (see [`../moe_lora_storm/README.md`](../moe_lora_storm/README.md); paths can be overridden in `src/paths.py`). Only the PVQD manifest is built here. `<pvqd_enh_chime/audio/tt>` is the `audio/tt/` folder of the downloaded mixtures (root README, "Data"); without `--pvqd_audio_dir`, the script reads `../moe_lora_storm/datasets/pvqd_enh_chime_original/audio/tt/`, where Track B expects them:
   ```bash
   .venv/bin/python scripts/build_cs433_manifest.py --pvqd_audio_dir <pvqd_enh_chime/audio/tt>
   OMP_NUM_THREADS=1 .venv/bin/python tests/test_cs433_cpu.py      # CPU check of the split pipeline
   ```

## Reproduction (EPFL Kuma, `mig24gb` partition)

Run the stages in order. Stage 3B starts from the Stage 2 checkpoint.

```bash
sbatch jobs/stage0_cs433.sbatch     # ~5 min   pretrained checkpoints, no training
sbatch jobs/stage1_cs433.sbatch     # ~50 min  full fine-tuning
sbatch jobs/stage2_cs433.sbatch     # ~75 min  + noise re-mixing
sbatch jobs/stage3_cs433.sbatch     # ~55 min  + voice conditioning (scored matched, blind and mismatched)
```

Training seed: 433. The selected checkpoint of each stage is `checkpoints/<run>/best_combo.pt`: the epoch with the highest validation score, SI-SDR + 5 × PESQ.

**Using our checkpoints instead of training.** Our three trained models are in [`../weights/C_conformer_mpsenet/`](../weights/README.md). For example:

```bash
python scripts/infer_stage3.py --ckpt ../weights/C_conformer_mpsenet/stage3b_voice_conditioning/best_combo.pt \
    --manifest data_cs433/pvqd_manifest_cs433.csv --split tt --enroll_mode matched --enhanced_dir <out dir>
```

## Results

`results/cs433_official/` holds the per-clip scores on PVQD test (`pvqd/`), VBD test (`vbd/`) and Libri-CHiME3 test (`libri/`). Next to them are summaries by health status, by diagnosis, on the balanced 16-speaker subset, and across domains. The `summary_report.md` and `paired_ci_summary.csv` files use *clip-level* paired tests. The report uses speaker-level tests (root README, "Evaluation protocol").
