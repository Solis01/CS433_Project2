# Tracks B and C: working notes (LoRA adapters, domain router, MP-SENet)

> **Status.** These are the working notes of Tracks B and C, written during the project. The PDF report is authoritative where the two differ. Significance levels in the report come from paired tests *over speakers* (report Tables 8 and 9). The much smaller clip-level p-values in the automatic result summaries are not repeated here.

All numbers are on the shared PVQD-CHiME split (seed 433). The test set has 264 clips: 168 from 29 dysphonic speakers ("patients") and 96 from 16 healthy speakers. The four metrics are the same in all tracks: ESTOI, PESQ (`pesqc2`), fwSSNR (`pysepm.fwSNRseg`) and SI-SDR.

---

## Summary

**Track B** ([`moe_lora_storm/`](../../moe_lora_storm/README.md)): a frozen StoRM U-Net with small trained additions.
- **LoRA** (`EXP03`) trains 429k parameters (1.6% of the model) and reaches 12.64 dB SI-SDR on patients, against 12.72 dB for full fine-tuning of the same U-Net (`EXP02`).
- **Noise re-mixing** (`EXP08 DA1`) re-mixes each training clip on the fly with the nine CHiME-3 training sessions. It raises patient SI-SDR to 12.85 dB: +0.21 dB [0.15, 0.28] over `EXP03` and +0.13 dB [0.07, 0.20] over `EXP02` (speaker bootstrap, 95% CI).
- **Domain router** (`O1-3Way-DA1`). A 2,563-parameter classifier sends each input to one of three models: the pretrained U-Net, a VBD expert (`EXP04`: a soft-gated mixture of 4 rank-2 LoRA experts trained on VBD), or `EXP08`. It keeps 12.67 dB on patients and reaches 20.10 dB on VBD. Its VBD expert was trained on VBD training audio, so VBD is not an unseen domain for this system. Inputs from a domain without its own expert, such as Libri-CHiME3, fall back to the pretrained U-Net.
- **WavLM conditioning** (`EXP07C`, appendix) reaches 12.94 dB on patients. It also changes the loss (it adds multi-resolution STFT and SI-SDR terms), so its +0.23 dB over `EXP02` cannot be attributed to the conditioning. Using the speaker's own recording instead of none adds 0.04 dB.

**Track C** ([`mp_senet_path/`](../../mp_senet_path/README.md)): MP-SENet, a Conformer network with 2.26M parameters (2.66M with voice conditioning), about a tenth of the U-Net.
- **Full fine-tuning** (`Stage 1`) reaches 13.37 dB on patients, +0.64 dB [0.45, 0.83] over the fine-tuned U-Net `E1` (27 of 29 patients improve). The two models differ in pretraining data, losses and training schedule as well as in architecture, so this gain cannot be attributed to the architecture alone. The Conformer's MetricGAN loss directly optimises an estimate of PESQ, which likely explains much of its PESQ margin.
- **Noise re-mixing** (`Stage 2`) adds 0.20 dB [0.14, 0.25].
- **Voice conditioning** (`Stage 3B`) adds 0.03 dB [0.02, 0.05] on top of Stage 2. Using the speaker's own recording beats running blind by only 0.01 dB. This effect is too small to matter in practice.
- **Forgetting.** Stage 3B has the best patient scores of the study (13.60 dB), but adaptation lowers its VBD score by about 7.7 dB relative to the pretrained Conformer.

---

## 1. Shared evaluation protocol and cross-track check

- **Splits.** All tracks use [`data/splits/pvqd_chime/`](../../data/splits/pvqd_chime/README.md) (seed 433) and the gender-balanced subset [`results/analysis/balanced16/balanced16_files.csv`](../../results/analysis/balanced16/balanced16_files.csv) (4 healthy male, 4 healthy female, 4 male patients and 4 female patients; 6 clips each). VoiceBank-DEMAND uses 26 training speakers (10,802 clips), 2 validation speakers (p226, p287; 770 clips) and 2 test speakers (p232, p257; 824 clips), all at 16 kHz.
- **No leakage.** Noise re-mixing uses only the 1,230 PVQD training clips and the nine CHiME-3 *training* sessions (`build_stats.json -> noise_sessions["tr"]`). The voice recording used by `Stage 3B` (≈2 s) and `EXP07C` always comes from a *different* sentence of the same speaker. Speakers with a single clip, such as `PT123` in the test set, run blind.
- **Metric agreement across tracks.** On the 264 noisy test inputs, the Track C scores and the Track A scores differ by at most 1.6e-15 in ESTOI, 0 in PESQ, 4.2e-13 dB in fwSSNR and 9.0e-5 dB in SI-SDR. In addition, `EXP02` (13.50 dB on all 264 clips) matches the 3-seed mean of `E1` (13.50 dB). VBD is the exception. Track A resamples the 48 kHz test audio on the fly (pretrained U-Net: 14.17 dB), while Tracks B and C read stored 16 kHz files (14.73 dB), so absolute VBD numbers should only be compared within one pipeline.

---

## 2. Results of all three tracks (PVQD test, Libri-CHiME3, VBD)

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
| **MP-SENet** | **`Stage 3B (own-voice ref)`** | **2.66M** | **13.60** | **0.7817** | **3.257** | **14.25** | **15.75** | **14.38** | **14.07** *(Blind 14.09)* | 12.20 |

*\* Track A VBD values come from a different pipeline: it resamples 48 kHz audio on the fly, and the pretrained U-Net scores 14.17 dB there instead of 14.73 dB. Compare them only through the change relative to that pretrained score: E1 −3.22, E2 −2.43, E2b −0.11 dB (`kd_report_en.md`). † `EXP07C` was evaluated without conditioning (`zero_cond`) on Libri-CHiME3 and VBD.*

---

## 3. Gender-balanced 16-speaker subset (`balanced16`, 96 clips)

Scores of the same systems, without retraining, on [`results/analysis/balanced16/balanced16_files.csv`](../../results/analysis/balanced16/balanced16_files.csv) (4 healthy M + 4 healthy F vs 4 pathological M + 4 pathological F, zero retraining):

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

## 4. Voice-recording ablation and paired comparisons

The voice-conditioned models can run with the speaker's own recording ("own"), with another speaker's recording ("other"), or with no recording ("none" for `EXP07C`, "blind" for `Stage 3B`). Below are the differences in SI-SDR on all 264 PVQD test clips (45 speakers), with a speaker-bootstrap 95% CI and an exact Wilcoxon test on per-speaker means (report Table 8). All differences are below 0.05 dB.

| Model | Comparison | Δ SI-SDR (dB) [95% CI] | Wilcoxon p |
|---|---|---:|---:|
| `EXP07C` | own vs. other | +0.031 [0.001, 0.070] | 0.177 |
| `EXP07C` | own vs. none | +0.043 [0.012, 0.081] | 0.064 |
| `Stage 3B` | own vs. blind | +0.012 [0.003, 0.023] | 0.0023 |
| `Stage 3B` | own vs. other | +0.017 [0.006, 0.028] | 0.0015 |

The main paired comparisons on the 29 test patients (168 clips), from report Table 9:

| Comparison | Δ SI-SDR (dB) [95% CI] | Patients better / worse | Wilcoxon p |
|---|---:|---:|---:|
| `EXP08 DA1` vs. `EXP03` | +0.211 [0.145, 0.281] | 25 / 4 | 4.7e-5 |
| `EXP08 DA1` vs. `EXP02` | +0.130 [0.068, 0.199] | 24 / 5 | 1.7e-3 |
| `EXP07C` vs. `EXP02` | +0.225 [0.151, 0.309] | 26 / 3 | 2.8e-5 |
| `Stage 1` vs. `E1` | +0.638 [0.451, 0.831] | 27 / 2 | 9.4e-7 |
| `Stage 2` vs. `Stage 1` | +0.195 [0.136, 0.248] | 28 / 1 | 3.4e-6 |
| `Stage 3B` vs. `Stage 2` | +0.032 [0.015, 0.049] | 23 / 6 | 2.4e-4 |
| `Stage 3B` vs. `E1` | +0.864 [0.694, 1.056] | 29 / 0 | 3.7e-9 |
| `Stage 3B` vs. `E2b` | +1.053 [0.871, 1.268] | 29 / 0 | 3.7e-9 |

With 29 speakers, the smallest possible exact two-sided p is 2/2^29 ≈ 3.7e-9.
