# `moe_lora_storm` — PEFT (LoRA / LoRA-MoE), Domain-Gated Anti-Forgetting, Dynamic Noise Augmentation & WavLM-FiLM on StoRM (`NCSN++M`)

This module implements parameter-efficient adaptation, multi-domain anti-forgetting routing, online dynamic CHiME-3 noise augmentation, and voice-conditioned FiLM modulation built on top of the predictive `sp-uhh/storm` (`NCSN++M`, 27.34M parameters) backbone. All primary experiments are evaluated on the shared `seed=433` split using the four official metrics (`ESTOI`, `PESQC2`, `pysepm.fwSNRseg`, `SI-SDR`).

> Note: The root `../storm/` directory is preserved untouched for the knowledge distillation track (`scripts/train.py`). Extended modules (`lora.py`, `lora_moe.py`, `s3_gated.py`, `compose.py`, `data_aug.py`, `voice_film.py`) reside self-contained inside `moe_lora_storm/`.

## Directory Layout

```text
moe_lora_storm/
├── sgmse/                                 # Extended StoRM core (LoRA, LoRA-MoE, DomainGate, DataAug, WavLM-FiLM)
├── train_finetune.py                      # EXP02: Full-parameter fine-tuning baseline (27.34M)
├── train_lora.py                          # EXP03: Parameter-efficient LoRA fine-tuning (all_r4, 429k = 1.57%)
├── train_lora_moe.py                      # EXP04: VBD multi-expert dynamic LoRA-MoE (soft / top-2)
├── train_exp05_s3_gated.py                # EXP05: Soft composition & gated adaptation ablations
├── train_exp07_voice_film.py              # EXP07C: WavLM-FiLM + dynamic noise + composite acoustic loss
├── train_exp08_da.py                      # EXP08 DA1: Online dynamic CHiME-3 train-only noise augmentation
├── scripts/
│   ├── prepare_pvqd_cs433.py              # Builds CS433 symlinks & manifests from ../data/splits/pvqd_chime/
│   ├── exp06_train_domain_gate.py         # Trains the 3-way DomainGate router
│   ├── exp06_eval_o1_o2.py                # O1-3Way parallel domain-routed inference
│   ├── exp07_extract_wavlm_cache.py       # Extracts frozen shallow WavLM-base speaker/voice embeddings
│   ├── eval_cs433_official.py             # Official 4-metric evaluator + balanced16 + Bootstrap CIs
│   └── exp06_bootstrap_ci.py              # 10,000x paired Bootstrap 95% CI & Wilcoxon test
├── jobs/                                  # EPFL Kuma SLURM job scripts (cs433_wave1/2/eval & EXP04)
├── results/cs433_official_metrics/        # Verified per-utterance CSVs, balanced16, and Bootstrap CIs
│   ├── summary_report.md                  # Full CS433 summary (all splits, balanced16, paired CIs)
│   ├── summary_pvqd_status.csv            # Pathological (168) vs Healthy (96) breakdown
│   ├── summary_pvqd_balanced16.csv        # Shared 16-speaker gender-balanced subset (96 clips)
│   ├── summary_pvqd_diag_group.csv        # Breakdown across 8 clinical diagnosis categories
│   └── paired_bootstrap_ci.json           # Paired Bootstrap 95% CIs
├── activate_storm.sh                      # Kuma compute-node environment activation script
└── requirements-kuma-lock.txt             # Locked Python environment dependencies
```

## Prerequisites (External Artifacts Excluded from Git)

1. **Shared split**: Uses `../data/splits/pvqd_chime/pvqd_chime_{train,val,test}.csv` (`seed=433`) and `../results/analysis/balanced16/balanced16_files.csv`.
2. **Audio & pretrained weights**:
   - Place `pvqd_enh_chime` (16 kHz), `VoiceBank-DEMAND` (16 kHz), `Libri-CHiME3` (16 kHz), and CHiME-3 `tr`-only `CH5` background noise segments under `datasets/` (gitignored).
   - Place the pretrained `NCSN++M` checkpoint (`wsj0_chime3_ncsnppm.ckpt`, identical to `epoch=318-pesq=0.00.ckpt`) under `checkpoints/` (gitignored).

## Reproduction (EPFL Kuma `mig24gb`)

```bash
cd moe_lora_storm
# 1. Prepare local CS433 symlinks and manifest
python scripts/prepare_pvqd_cs433.py

# 2. Train EXP02 / EXP03 / EXP08 / EXP07C on the seed=433 split
sbatch jobs/cs433_wave1_train.sbatch

# 3. Train 3-way DomainGate router and evaluate O1-3Way parallel system
sbatch jobs/cs433_wave2_zeroshot_and_o1.sbatch

# 4. Run unified official 4-metric, balanced16, and paired Bootstrap CI evaluation
sbatch jobs/cs433_eval_official.sbatch
```

See [`results/cs433_official_metrics/summary_report.md`](results/cs433_official_metrics/summary_report.md) and the unified report [`../docs/report/ym_report_en.md`](../docs/report/ym_report_en.md) for complete results.
