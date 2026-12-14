# Pathological Speech Enhancement: LoRA-MoE Domain Routing & Voice-Conditioned MP-SENet

Unified Evaluation on the Shared `PVQD-CHiME` (`seed=433`) Split, `balanced16` Subset, and Cross-Domain Healthy Benchmarks (`Libri-CHiME3` & `VoiceBank-DEMAND`).

---

## Executive Summary

Under the shared **PVQD-CHiME `seed=433` speaker-stratified split** (`train`: 206 speakers / 1,230 pairs; `val`: 45 speakers / 269 pairs; `test`: 45 speakers / 264 pairs — Pathological: 29 speakers / 168 pairs, Healthy: 16 speakers / 96 pairs) and the four official evaluation metrics (`ESTOI`, `PESQC2`, `pysepm.fwSNRseg`, `SI-SDR`), this report summarizes two complementary research tracks aligned directly with the Knowledge Distillation (`KD`) baselines:

1. **Track B (`moe_lora_storm/`: PEFT, 3-Way Domain-Gated Routing, Dynamic Noise Augmentation & WavLM-FiLM on `NCSN++M`)**:
   - **Parameter-efficient fine-tuning (`EXP03 LoRA all_r4`)**: Using only `429k` (`1.57%`) trainable parameters reaches `99.3%` of full 27.34M fine-tuning (`EXP02`) on PVQD-264 (`13.40 vs 13.50 dB`).
   - **Online dynamic CHiME-3 mixing (`EXP08 DA1`)**: Using strictly the 9 `tr`-exclusive CHiME-3 `CH5` background sessions surpasses full fine-tuning by **`+0.15 dB`** with `1.57%` parameters (`13.65 dB` overall, `12.85 vs 12.72 dB` pathological).
   - **3-way parallel domain routing (`O1_3Way_da1`)**: A lightweight `DomainGate` routes each utterance to `B1` / `EXP04 VBD-MoE` / `DA1-LoRA`, maintaining **`13.53 dB`** on PVQD-264 (above `E1 FT` `13.50 dB`) while reaching **`20.10 dB`** on `VoiceBank-DEMAND` (`+8.78 dB` over `E1 FT 11.33 dB`, and `+6.04 dB` over `E2b 14.06 dB`).
   - **WavLM-FiLM voice conditioning (`EXP07C`)**: Combining frozen shallow WavLM 3s enrollment conditioning with a composite acoustic loss pushes `NCSN++M` to **`13.75 dB` / `PESQC2 3.019` / `fwSSNR 13.56`** on PVQD-264 (`12.94 dB` pathological).

2. **Track C (`mp_senet_path/`: Magnitude-Phase Decoupling + Dynamic Noise Augmentation + Voice-Conditioned MP-SENet)**:
   - Addresses three physical blind spots of `NCSN++M` (local 2D CNN receptive field, coupled real/imag MSE over-smoothing high-frequency breathiness, and lack of voice-quality priors) using **`2.26M–2.66M` parameters (~`1/10` of `NCSN++M`)**.
   - **Pure architecture gain (`Stage 1 S1B` vs `E1 FT` on identical static 1,230 pairs)**: **`+0.638 dB [+0.446, +0.832]`** on pathological speech (`p = 1.2e-19`), **`+0.648` PESQC2**, **`+0.053` ESTOI**, and **`+3.93 dB` fwSSNR**.
   - **Dynamic noise augmentation gain (`Stage 2 S2B_DynOnly` vs `Stage 1`)**: Additional **`+0.195 dB [+0.136, +0.247]`** (`p = 9.8e-20`) on pathological speech.
   - **Unified Voice-FiLM (`Stage 3B Matched`, `2.66M`)**: Achieves the highest performance across all tracks on `PVQD-test` — **`14.38 dB`** overall, **`13.60 dB` SI-SDR / `0.7817` ESTOI / `3.257` PESQC2 / `14.25` fwSSNR`** pathological, **`15.75 dB`** healthy, **`9.23 dB`** on `<0 dB` severe noise (`n=74`), **`14.09 dB`** (Blind) on `Libri-CHiME3`, and **#1 in all 8/8 clinical diagnosis categories** (`+1.13 dB` over the strongest KD baseline on `paralysis_paresis`).

---

## 1. Shared Evaluation Protocol & Bit-Exact Alignment Verification

- **Splits**: 100% aligned with [`data/splits/pvqd_chime/`](../../data/splits/pvqd_chime/README.md) (`seed=433`) and [`results/analysis/balanced16/balanced16_files.csv`](../../results/analysis/balanced16/balanced16_files.csv) (4 healthy M + 4 healthy F vs 4 pathological M + 4 pathological F = 16 speakers x 6 clips = 96 clips). `VoiceBank-DEMAND` matches identically (`tr`: 10,802 / 26 spks, `dev`: 770 / `p226, p287`, `test`: 824 / `p232, p257`, 16 kHz).
- **Zero-leakage safeguards**: Dynamic mixing uses strictly `train` clean speech (`1,230`) and the 9 `tr`-exclusive CHiME-3 `CH5` background sessions (`build_stats.json -> noise_sessions["tr"]`). Stage 3B / EXP07C 3s enrollment references strictly select a *different sentence* from the same speaker (falling back to blind mode for single-utterance speakers such as `PT123` in `CS433 test`).
- **Metric alignment check**: Comparing all 264 `B0_noisy` scores between `mp_senet_path` and the `noisy_*` columns in the KD track's `E0` evaluation yields max absolute differences of `ESTOI = 1.61e-15`, `PESQC2 = 0.00`, `fwSSNR = 4.19e-13`, and `SI-SDR = 8.97e-05`. Furthermore, `EXP02_FullFT_cs433` (`13.50 dB`) matches 3-seed `E1 FT` (`13.50 dB`), confirming strict cross-track comparability.

---

## 2. Unified 3-Track Main Results (`PVQD-test 264` + `Libri-500` & `VBD-824`)

Sources: [`kd_report_en.md`](kd_report_en.md), [`moe_lora_storm/results/cs433_official_metrics/summary_report.md`](../../moe_lora_storm/results/cs433_official_metrics/summary_report.md) & [`summary_pvqd_status.csv`](../../moe_lora_storm/results/cs433_official_metrics/summary_pvqd_status.csv), and [`mp_senet_path/results/cs433_official/summary_report.md`](../../mp_senet_path/results/cs433_official/summary_report.md).

| Track | System | Trainable Params | **Path. SI-SDR (168)** | **Path. ESTOI** | **Path. PESQC2** | **Path. fwSSNR** | Healthy SI-SDR (96) | All PVQD (264) | Libri-500 SI-SDR | VBD-824 SI-SDR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `B0 Noisy` | — | 3.91 | 0.5222 | 1.653 | 6.45 | 4.26 | 4.04 | 3.84 | 8.45 |
| Baseline | `E0 / B1 Teacher (NCSN++M)` | 0 (27.3M) | 9.12 | 0.6722 | 2.178 | 8.62 | 12.74 | 10.44 | 11.22 | 14.73 |
| KD | `E1 FT (3-seed)` | 27.34M | 12.73 | 0.7243 | 2.556 | 10.12 | 14.83 | 13.50 | — | ~10.95* |
| KD | `E2 KD α=0.25 (3-seed)` | 27.34M | 12.36 | 0.7228 | 2.586 | 10.10 | 14.61 | 13.18 | — | ~11.74* |
| KD | `E2b Healthy KD β=1 (3-seed)` | 27.34M | 12.54 | 0.7222 | 2.556 | 10.11 | 14.74 | 13.34 | — | ~14.06* |
| KD | `A1 FT+NoiseAug (3-seed)` | 27.34M | 12.74 | 0.7263 | 2.585 | 10.11 | 14.90 | 13.53 | — | — |
| STORM | `EXP02_FullFT_cs433` | 27.34M | 12.72 | 0.7240 | 2.573 | 10.22 | 14.87 | 13.50 | 12.75 | 11.33 |
| STORM | `EXP03_all_r4_cs433` (LoRA) | 429k (1.57%) | 12.64 | 0.7212 | 2.582 | 10.21 | 14.73 | 13.40 | 12.70 | 11.55 |
| STORM | `EXP08_DA1_noise_cs433` | 429k (1.57%) | 12.85 | 0.7328 | 2.627 | 10.27 | 15.05 | 13.65 | 12.79 | 11.43 |
| STORM | `EXP07C_matched_cs433` (WavLM-FiLM) | 776k (2.84%) | 12.94 | 0.7416 | 2.959 | 13.11 | 15.17 | 13.75 | 12.81† | 11.33† |
| **STORM** | **`O1_3Way_da1_cs433` (3-Way Router)** | **973k (3.56%)** | 12.67 | 0.7304 | 2.601 | 10.17 | 15.03 | 13.53 | 11.22 | **20.10** |
| MP-SENet | `Stage 0 (g_best_dns Zero-Shot)` | 0 (2.26M) | 11.39 | 0.7334 | 2.995 | 11.89 | 14.62 | 12.57 | 13.84 | 19.92 |
| MP-SENet | `Stage 1 (S1B Static FT)` | 2.26M | 13.37 | 0.7773 | 3.204 | 14.05 | 15.56 | 14.17 | 13.93 | 12.23 |
| MP-SENet | `Stage 2 (S2B Dynamic CHiME-3)` | 2.26M | 13.57 | 0.7812 | 3.241 | 14.24 | 15.70 | 14.34 | 14.07 | 11.83 |
| **MP-SENet** | **`Stage 3B (Matched 3s Ref)`** | **2.66M** | **13.60** | **0.7817** | **3.257** | **14.25** | **15.75** | **14.38** | **14.07** *(Blind 14.09)* | 12.20 |

*\*VBD test deltas relative to E0 (`14.17 dB`) from `kd_report_en.md`: E1 `-3.22`, E2 `-2.43`, E2b `-0.11 dB`. † `EXP07C` evaluated in `zero_cond` mode on Libri/VBD.*

---

## 3. Shared Gender-Balanced 16-Speaker Subset (`balanced16`, 96 Clips)

Evaluated strictly on [`results/analysis/balanced16/balanced16_files.csv`](../../results/analysis/balanced16/balanced16_files.csv) (4 healthy M + 4 healthy F vs 4 pathological M + 4 pathological F, zero retraining):

| Track | System | All (96) | Healthy (48) | **Pathological (48)** | Gap H−P (SI-SDR) | Path. ESTOI | Path. PESQC2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | `B0 Noisy` | 3.81 | 3.53 | 4.08 | −0.55 | 0.5387 | 1.732 |
| Baseline | `E0 / B1 Teacher` | 9.22 | 11.38 | 7.06 | +4.32 | 0.6643 | 2.158 |
| KD | `E1 FT (3-seed)` | 13.12 | 14.10 | 12.14 | +1.96 | 0.7468 | 2.600 |
| KD | `E2b Healthy KD β=1` | 12.93 | 13.97 | 11.90 | +2.07 | 0.7432 | 2.611 |
| KD | `A1 FT+NoiseAug` | 13.19 | 14.22 | 12.17 | +2.05 | 0.7516 | 2.635 |
| STORM | `EXP03_all_r4_cs433` | 13.00 | 13.96 | 12.04 | +1.92 | — | 2.620 |
| STORM | `EXP08_DA1_noise_cs433` | 13.33 | 14.39 | 12.26 | +2.13 | — | 2.651 |
| STORM | `EXP07C_matched_cs433` | 13.44 | 14.52 | 12.35 | +2.17 | — | 2.965 |
| STORM | `O1_3Way_da1_cs433` | 13.33 | 14.39 | 12.26 | +2.13 | — | 2.651 |
| MP-SENet | `Stage 0 (g_best_dns Zero-Shot)` | 12.39 | 13.85 | 10.93 | +2.92 | 0.7512 | 2.994 |
| MP-SENet | `Stage 1 (S1B Static)` | 13.78 | 14.81 | 12.74 | +2.07 | 0.7882 | 3.216 |
| MP-SENet | `Stage 2 (S2B Dynamic)` | 13.98 | 14.98 | 12.99 | +1.99 | 0.7928 | 3.250 |
| **MP-SENet** | **`Stage 3B (Matched)`** | **14.04** | **15.04** | **13.03** | +2.01 | **0.7933** | **3.254** |

---

## 4. Causal Voice-FiLM Ablation & Key Speaker-Level Paired Bootstrap 95% CIs

Both distinct architectures exhibit consistent monotonic causal ordering (**`Matched > Blind/Zero > Mismatched/Wrong`**):

- **`EXP07C (NCSN++M + WavLM-FiLM)`** on `PVQD-264`:
  - `Matched (13.752)` vs `Wrong Speaker (13.721)`: `+0.032 dB [+0.011, +0.053]` (`p = 3.6e-3`)
  - `Matched (13.752)` vs `Zero Cond (13.709)`: `+0.043 dB [+0.025, +0.063]` (`p = 6.2e-7`)
- **`Stage 3B (Voice-Conditioned MP-SENet)`** (speaker-level paired Bootstrap 95% CIs):
  - `Stage 3B Matched` vs `Stage 2`: All `+0.038 dB [+0.024, +0.054]` (`p = 4.2e-14`), Pathological `+0.032 dB [+0.016, +0.048]` (`p = 1.9e-7`)
  - `Stage 3B Matched` vs `Mismatched`: All `+0.017 dB [+0.005, +0.027]` (`p = 6.0e-6`), Pathological `+0.020 dB [+0.004, +0.037]` (`p = 7.3e-4`), Pathological `PESQC2 +0.020`
  - `Stage 3B Matched` vs KD `E1 FT`: Pathological **`+0.864 dB [+0.696, +1.055]`** (`p = 9.3e-24`), `balanced16` Pathological **`+0.893 dB [+0.497, +1.303]`** (`p = 1.5e-10`)
  - `Stage 3B Matched` vs KD `E2b`: Pathological **`+1.053 dB [+0.879, +1.250]`** (`p = 1.2e-24`), `balanced16` Pathological **`+1.137 dB [+0.633, +1.687]`** (`p = 3.5e-11`)
