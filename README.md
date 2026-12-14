# Pathological Speech Enhancement — KD, Domain-Gated LoRA-MoE & Voice-Conditioned MP-SENet

**EPFL CS-433 Machine Learning Project 2**

This repository integrates three complementary approaches to low-resource pathological speech enhancement, all evaluated under a unified **speaker-stratified `PVQD-CHiME` split (`seed=433`)**, a shared **16-speaker gender-balanced subset (`balanced16`)**, cross-domain healthy benchmarks (`VoiceBank-DEMAND`, `Libri-CHiME3`), and four official speech enhancement metrics (`ESTOI`, `PESQC2`, `pysepm.fwSNRseg`, `SI-SDR`).

---

## Unified Benchmark & Protocol

- **PVQD-CHiME (`seed=433`)**: 1,763 utterances from 296 speakers (`16 kHz` mono WAV, CHiME-3 `BUS/CAF/PED/STR` noise at `SNR ~ U[-6, 14] dB`) — `train`: 206 speakers / 1,230 clips; `val`: 45 speakers / 269 clips; `test`: 45 speakers / 264 clips (**Pathological**: 29 speakers / 168 clips; **Healthy**: 16 speakers / 96 clips). See [`data/splits/pvqd_chime/README.md`](data/splits/pvqd_chime/README.md).
- **Gender-Balanced Subset (`balanced16`)**: 16 test speakers × 6 clips = 96 clips (4 healthy M, 4 healthy F, 4 pathological M, 4 pathological F). See [`results/analysis/balanced16/balanced16_summary.md`](results/analysis/balanced16/balanced16_summary.md).
- **Out-of-Domain Healthy Sets**: Official `VoiceBank-DEMAND` (`train`: 10,802 / 26 spks, `dev`: 770 / `p226, p287`, `test`: 824 / `p232, p257`, `16 kHz`) and `Libri-CHiME3 test` (`500` clips, `40` speakers).
- **Official Metrics**: `ESTOI` (`pystoi extended=True`), `PESQC2` (`pesqc2 wb`), `fwSSNR` (`pysepm.fwSNRseg`), and `SI-SDR` (`sp-uhh/storm`).

---

## Repository Structure

```text
CS433_Project2/
├── README.md                              # Project overview, protocol, and unified 3-track results
├── data/splits/pvqd_chime/                # Shared speaker-stratified seed=433 PVQD-CHiME split CSVs
├── storm/ & scripts/                      # Track A: Knowledge Distillation & L2-SP / Curriculum / Aug on StoRM
├── moe_lora_storm/                        # Track B: LoRA, VBD-MoE, 3-Way DomainGate, Dynamic Aug & WavLM-FiLM
├── mp_senet_path/                         # Track C: Voice-Conditioned MP-SENet (Mag-Phase Decoupling + Voice-FiLM)
├── docs/report/
│   ├── kd_report_en.md                    # Track A (KD) detailed experimental report
│   ├── ym_report_en.md                    # Tracks B & C detailed report + unified 3-track tables
│   └── figures/kd_tradeoff_en.png         # KD retention vs. adaptation trade-off plot
└── results/
    ├── analysis/balanced16/               # Shared 16-speaker gender-balanced subset scripts & scores
    └── kuma/                              # Track A raw per-utterance official scores & summaries
```

---

## Three-Track Reproduction Summary

1. **Track A — Knowledge Distillation (`scripts/` + `storm/`)**:
   - Environment lock: [`requirements-kuma-lock.txt`](requirements-kuma-lock.txt).
   - Entry points: [`scripts/train.py`](scripts/train.py), [`scripts/evaluate.py`](scripts/evaluate.py), [`scripts/analysis/balanced16.py`](scripts/analysis/balanced16.py).
   - Detailed methodology & findings: [`docs/report/kd_report_en.md`](docs/report/kd_report_en.md).

2. **Track B — PEFT, Domain-Gated Routing & WavLM-FiLM (`moe_lora_storm/`)**:
   - Dedicated guide & SLURM workflow: [`moe_lora_storm/README.md`](moe_lora_storm/README.md).
   - Official CS433 metric tables & Bootstrap CIs: [`moe_lora_storm/results/cs433_official_metrics/summary_report.md`](moe_lora_storm/results/cs433_official_metrics/summary_report.md).

3. **Track C — Voice-Conditioned MP-SENet (`mp_senet_path/`)**:
   - Dedicated guide, upstream dependency setup & SLURM workflow: [`mp_senet_path/README.md`](mp_senet_path/README.md).
   - Official CS433 metric tables & Bootstrap CIs: [`mp_senet_path/results/cs433_official/summary_report.md`](mp_senet_path/results/cs433_official/summary_report.md).

---

## Unified Headline Results (`PVQD-CHiME test`, `seed=433`)

| Track | System | Trainable Params | Path. SI-SDR (168) | Path. ESTOI | Path. PESQC2 | Path. fwSSNR | All PVQD (264) | `bal16` Path. (48) | VBD-824 SI-SDR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `B0 Noisy` | — | 3.91 | 0.5222 | 1.653 | 6.45 | 4.04 | 4.08 | 8.45 |
| Baseline | `E0 / B1 Teacher (NCSN++M)` | 0 (27.3M) | 9.12 | 0.6722 | 2.178 | 8.62 | 10.44 | 7.06 | 14.73 |
| Track A (KD) | `E1 FT` (3-seed) | 27.34M | 12.73 | 0.7243 | 2.556 | 10.12 | 13.50 | 12.14 | ~10.95 |
| Track A (KD) | `E2 KD α=0.25` (3-seed) | 27.34M | 12.36 | 0.7228 | 2.586 | 10.10 | 13.18 | 11.55 | ~11.74 |
| Track A (KD) | `E2b Healthy KD β=1` (3-seed) | 27.34M | 12.54 | 0.7222 | 2.556 | 10.11 | 13.34 | 11.90 | ~14.06 |
| Track A (KD) | `A1 FT+NoiseAug` (3-seed) | 27.34M | 12.74 | 0.7263 | 2.585 | 10.11 | 13.53 | 12.17 | — |
| Track B (STORM) | `EXP03_all_r4` (LoRA) | 429k (1.57%) | 12.64 | 0.7212 | 2.582 | 10.21 | 13.40 | 12.04 | 11.55 |
| Track B (STORM) | `EXP08_DA1_noise` | 429k (1.57%) | 12.85 | 0.7328 | 2.627 | 10.27 | 13.65 | 12.26 | 11.43 |
| Track B (STORM) | `EXP07C_matched` (WavLM-FiLM) | 776k (2.84%) | 12.94 | 0.7416 | 2.959 | 13.11 | 13.75 | 12.35 | 11.33 |
| Track B (STORM) | `O1_3Way_da1` (3-Way Router) | 973k (3.56%) | 12.67 | 0.7304 | 2.601 | 10.17 | 13.53 | 12.26 | **20.10** |
| Track C (MP-SENet) | `Stage 0` (`g_best_dns` Zero-Shot) | 0 (2.26M) | 11.39 | 0.7334 | 2.995 | 11.89 | 12.57 | 10.93 | 19.92 |
| Track C (MP-SENet) | `Stage 1` (`S1B` Static FT) | 2.26M | 13.37 | 0.7773 | 3.204 | 14.05 | 14.17 | 12.74 | 12.23 |
| Track C (MP-SENet) | `Stage 2` (`S2B` Dynamic CHiME-3) | 2.26M | 13.57 | 0.7812 | 3.241 | 14.24 | 14.34 | 12.99 | 11.83 |
| **Track C (MP-SENet)** | **`Stage 3B` (`Matched` Voice-FiLM)** | **2.66M** | **13.60** | **0.7817** | **3.257** | **14.25** | **14.38** | **13.03** | 12.20 |

For complete cross-domain tables, 8-diagnosis breakdowns, causal FiLM ablations, and speaker-level paired Bootstrap 95% CIs, see [`docs/report/kd_report_en.md`](docs/report/kd_report_en.md) and [`docs/report/ym_report_en.md`](docs/report/ym_report_en.md).
