# MP-SENet (CS433 seed=433 Split) Official 4-Metric Summary

Metrics: **ESTOI** (`pystoi extended=True`), **PESQC2** (`pesqc2 wb`), **fwSSNR** (`pysepm.fwSNRseg`), **SI-SDR** (`sp-uhh/storm`).
Split: PVQD-CHiME `seed=433` — test `n=264` (45 spks: Pathological `168 / 29`, Healthy `96 / 16`, `<0 dB` `74`) + shared `balanced16` (`96 / 16`: 4 HM + 4 HF + 4 PM + 4 PF).

## 1. PVQD-test Pathological (168 clips / 29 spks) & Healthy (96 clips / 16 spks)

| System | Path SI-SDR | Path ESTOI | Path PESQC2 | Path fwSSNR | Healthy SI-SDR | All SI-SDR (264) | `<0 dB` SI-SDR (74) | Gap H−P [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 Noisy | **3.91** | 0.5222 | 1.653 | 6.45 | 4.26 | 4.04 | -3.53 | +0.35 [-1.11, +1.82] |
| E0 Teacher (NCSN++M) | **9.12** | 0.6722 | 2.178 | 8.62 | 12.74 | 10.44 | 5.20 | +3.62 [+1.20, +5.90] |
| E1 FT (NCSN++M, 3-seed) | **12.73** | 0.7243 | 2.556 | 10.12 | 14.83 | 13.50 | 7.94 | +2.10 [+0.66, +3.58] |
| E2 KD a=0.25 (3-seed) | **12.36** | 0.7228 | 2.586 | 10.10 | 14.61 | 13.18 | 7.64 | +2.25 [+0.65, +3.84] |
| E2b Healthy KD b=1 (3-seed) | **12.54** | 0.7222 | 2.556 | 10.11 | 14.74 | 13.34 | 7.86 | +2.19 [+0.69, +3.72] |
| C1 FT+Curriculum (3-seed) | **12.75** | 0.7265 | 2.583 | 10.15 | 14.87 | 13.52 | 7.93 | +2.12 [+0.68, +3.60] |
| A1 FT+NoiseAug (3-seed) | **12.74** | 0.7263 | 2.585 | 10.11 | 14.90 | 13.53 | 8.01 | +2.16 [+0.71, +3.65] |
| stage0_zeroshot_dns_cs433 | **11.39** | 0.7334 | 2.995 | 11.89 | 14.62 | 12.57 | 7.83 | +3.22 [+1.27, +5.36] |
| stage0_zeroshot_vb_cs433 | **5.29** | 0.5886 | 2.284 | 9.40 | 8.54 | 6.47 | -1.35 | +3.25 [+0.96, +5.38] |
| stage1_s1b_metricgan_sisdr_cs433 | **13.37** | 0.7773 | 3.204 | 14.05 | 15.56 | 14.17 | 8.95 | +2.19 [+0.81, +3.56] |
| stage2_s2b_dynonly_mg_cs433 | **13.57** | 0.7812 | 3.241 | 14.24 | 15.70 | 14.34 | 9.17 | +2.14 [+0.77, +3.49] |
| stage3_s3b_enroll_film_cs433_blind | **13.59** | 0.7818 | 3.243 | 14.21 | 15.74 | 14.37 | 9.21 | +2.15 [+0.76, +3.51] |
| stage3_s3b_enroll_film_cs433_matched | **13.60** | 0.7817 | 3.257 | 14.25 | 15.75 | 14.38 | 9.23 | +2.16 [+0.77, +3.52] |
| stage3_s3b_enroll_film_cs433_mismatched | **13.58** | 0.7813 | 3.237 | 14.21 | 15.74 | 14.36 | 9.21 | +2.16 [+0.79, +3.52] |

## 2. Shared Balanced 16-Speaker Subset (`balanced16`, 96 clips: 4 HM + 4 HF + 4 PM + 4 PF)

| System | All (96) | Healthy (48) | Pathological (48) | Gap H−P [95% CI] | Path ESTOI | Path PESQC2 | Path fwSSNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Noisy | 3.81 | 3.53 | **4.08** | -0.55 [-2.60, +1.53] | 0.5387 | 1.732 | 6.65 |
| E0 Teacher (NCSN++M) | 9.22 | 11.38 | **7.06** | +4.32 [-1.09, +9.44] | 0.6643 | 2.158 | 8.23 |
| E1 FT (NCSN++M, 3-seed) | 13.12 | 14.10 | **12.14** | +1.96 [-0.84, +4.55] | 0.7468 | 2.600 | 10.15 |
| E2 KD a=0.25 (3-seed) | 12.68 | 13.81 | **11.55** | +2.26 [-0.86, +5.18] | 0.7429 | 2.636 | 10.02 |
| E2b Healthy KD b=1 (3-seed) | 12.93 | 13.97 | **11.90** | +2.07 [-0.83, +4.76] | 0.7432 | 2.611 | 10.15 |
| C1 FT+Curriculum (3-seed) | 13.15 | 14.13 | **12.18** | +1.96 [-0.86, +4.54] | 0.7509 | 2.633 | 10.21 |
| A1 FT+NoiseAug (3-seed) | 13.19 | 14.22 | **12.17** | +2.05 [-0.71, +4.67] | 0.7516 | 2.635 | 10.21 |
| stage0_zeroshot_dns_cs433 | 12.39 | 13.85 | **10.93** | +2.92 [-0.59, +6.41] | 0.7512 | 2.994 | 12.22 |
| stage0_zeroshot_vb_cs433 | 5.98 | 7.36 | **4.61** | +2.75 [-0.94, +6.14] | 0.5825 | 2.256 | 9.16 |
| stage1_s1b_metricgan_sisdr_cs433 | 13.78 | 14.81 | **12.74** | +2.07 [-0.55, +4.42] | 0.7882 | 3.216 | 14.12 |
| stage2_s2b_dynonly_mg_cs433 | 13.98 | 14.98 | **12.99** | +1.99 [-0.59, +4.29] | 0.7928 | 3.250 | 14.31 |
| stage3_s3b_enroll_film_cs433_blind | 14.02 | 15.03 | **13.02** | +2.01 [-0.60, +4.36] | 0.7932 | 3.254 | 14.28 |
| stage3_s3b_enroll_film_cs433_matched | 14.04 | 15.04 | **13.03** | +2.01 [-0.60, +4.35] | 0.7933 | 3.254 | 14.26 |
| stage3_s3b_enroll_film_cs433_mismatched | 14.02 | 15.03 | **13.01** | +2.02 [-0.59, +4.36] | 0.7931 | 3.248 | 14.28 |

## 3. Cross-Domain Generalization (Libri-CHiME3 tt 500 & VBD-tt 824)

| Dataset | System | n | ESTOI | PESQC2 | fwSSNR | SI-SDR (dB) |
|---|---|---:|---:|---:|---:|---:|
| libri | stage1_s1b_metricgan_sisdr_cs433 | 500 | 0.8397 | 3.3240 | 14.16 | 13.93 |
| libri | stage2_s2b_dynonly_mg_cs433 | 500 | 0.8428 | 3.3624 | 14.34 | 14.07 |
| libri | stage3_s3b_enroll_film_cs433_blind | 500 | 0.8431 | 3.3608 | 14.32 | 14.09 |
| libri | stage3_s3b_enroll_film_cs433_matched | 500 | 0.8423 | 3.3511 | 14.32 | 14.07 |
| vbd | stage1_s1b_metricgan_sisdr_cs433 | 824 | 0.8857 | 3.7866 | 15.19 | 12.23 |
| vbd | stage2_s2b_dynonly_mg_cs433 | 824 | 0.8844 | 3.7301 | 15.08 | 11.83 |
| vbd | stage3_s3b_enroll_film_cs433_blind | 824 | 0.8850 | 3.7254 | 15.14 | 12.11 |
| vbd | stage3_s3b_enroll_film_cs433_matched | 824 | 0.8855 | 3.7416 | 15.19 | 12.20 |

## 4. Key Speaker-Level Paired Bootstrap 95% CIs (SI-SDR, dB)

| Comparison (A − B) | Subset | ΔSI-SDR (dB) [95% CI] | Wilcoxon p |
|---|---|---:|---:|
| stage0_zeroshot_dns_cs433 − teammate_E1_FT | all_264 | -0.930 [-1.827, -0.254] | 6.969e-05 |
| stage0_zeroshot_dns_cs433 − teammate_E1_FT | pathological_168 | -1.338 [-2.682, -0.318] | 1.861e-05 |
| stage0_zeroshot_dns_cs433 − teammate_E1_FT | healthy_96 | -0.215 [-0.625, +0.103] | 4.068e-01 |
| stage0_zeroshot_dns_cs433 − teammate_E1_FT | balanced16_path_48 | -1.216 [-2.439, -0.221] | 2.564e-04 |
| stage0_zeroshot_dns_cs433 − teammate_E2b_HealthyKD | all_264 | -0.776 [-1.648, -0.147] | 5.988e-03 |
| stage0_zeroshot_dns_cs433 − teammate_E2b_HealthyKD | pathological_168 | -1.150 [-2.444, -0.165] | 2.760e-03 |
| stage0_zeroshot_dns_cs433 − teammate_E2b_HealthyKD | healthy_96 | -0.123 [-0.450, +0.159] | 5.811e-01 |
| stage0_zeroshot_dns_cs433 − teammate_E2b_HealthyKD | balanced16_path_48 | -0.972 [-2.185, -0.041] | 4.198e-03 |
| stage0_zeroshot_dns_cs433 − teammate_A1_NoiseAug | all_264 | -0.961 [-1.872, -0.281] | 3.953e-05 |
| stage0_zeroshot_dns_cs433 − teammate_A1_NoiseAug | pathological_168 | -1.348 [-2.696, -0.314] | 3.747e-05 |
| stage0_zeroshot_dns_cs433 − teammate_A1_NoiseAug | healthy_96 | -0.282 [-0.694, +0.042] | 2.127e-01 |
| stage0_zeroshot_dns_cs433 − teammate_A1_NoiseAug | balanced16_path_48 | -1.246 [-2.471, -0.241] | 1.044e-04 |
| stage0_zeroshot_vb_cs433 − teammate_E1_FT | all_264 | -7.022 [-7.846, -6.220] | 4.727e-45 |
| stage0_zeroshot_vb_cs433 − teammate_E1_FT | pathological_168 | -7.439 [-8.701, -6.276] | 2.547e-29 |
| stage0_zeroshot_vb_cs433 − teammate_E1_FT | healthy_96 | -6.292 [-7.185, -5.479] | 1.781e-17 |
| stage0_zeroshot_vb_cs433 − teammate_E1_FT | balanced16_path_48 | -7.532 [-8.880, -6.038] | 7.105e-15 |
| stage0_zeroshot_vb_cs433 − teammate_E2b_HealthyKD | all_264 | -6.868 [-7.685, -6.077] | 4.727e-45 |
| stage0_zeroshot_vb_cs433 − teammate_E2b_HealthyKD | pathological_168 | -7.250 [-8.517, -6.109] | 2.547e-29 |
| stage0_zeroshot_vb_cs433 − teammate_E2b_HealthyKD | healthy_96 | -6.200 [-7.033, -5.407] | 1.781e-17 |
| stage0_zeroshot_vb_cs433 − teammate_E2b_HealthyKD | balanced16_path_48 | -7.289 [-8.711, -5.755] | 7.105e-15 |
| stage0_zeroshot_vb_cs433 − teammate_A1_NoiseAug | all_264 | -7.053 [-7.872, -6.248] | 4.727e-45 |
| stage0_zeroshot_vb_cs433 − teammate_A1_NoiseAug | pathological_168 | -7.449 [-8.716, -6.281] | 2.547e-29 |
| stage0_zeroshot_vb_cs433 − teammate_A1_NoiseAug | healthy_96 | -6.359 [-7.262, -5.541] | 1.781e-17 |
| stage0_zeroshot_vb_cs433 − teammate_A1_NoiseAug | balanced16_path_48 | -7.562 [-8.930, -6.047] | 7.105e-15 |
| stage0_zeroshot_vb_cs433 − stage0_zeroshot_dns_cs433 | all_264 | -6.092 [-7.185, -4.893] | 7.012e-39 |
| stage0_zeroshot_vb_cs433 − stage0_zeroshot_dns_cs433 | pathological_168 | -6.101 [-7.734, -4.375] | 2.237e-23 |
| stage0_zeroshot_vb_cs433 − stage0_zeroshot_dns_cs433 | healthy_96 | -6.077 [-6.984, -5.207] | 1.781e-17 |
| stage0_zeroshot_vb_cs433 − stage0_zeroshot_dns_cs433 | balanced16_path_48 | -6.317 [-8.396, -4.189] | 1.361e-10 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E1_FT | all_264 | +0.672 [+0.543, +0.801] | 2.447e-31 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E1_FT | pathological_168 | +0.638 [+0.446, +0.832] | 1.205e-19 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E1_FT | healthy_96 | +0.732 [+0.602, +0.860] | 2.112e-13 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E1_FT | balanced16_path_48 | +0.602 [+0.217, +0.974] | 1.164e-06 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E2b_HealthyKD | all_264 | +0.825 [+0.701, +0.990] | 5.664e-34 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E2b_HealthyKD | pathological_168 | +0.827 [+0.658, +1.021] | 4.919e-22 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E2b_HealthyKD | healthy_96 | +0.823 [+0.620, +1.035] | 1.325e-13 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_E2b_HealthyKD | balanced16_path_48 | +0.845 [+0.390, +1.372] | 4.964e-08 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_A1_NoiseAug | all_264 | +0.641 [+0.507, +0.777] | 9.445e-30 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_A1_NoiseAug | pathological_168 | +0.628 [+0.430, +0.826] | 1.414e-18 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_A1_NoiseAug | healthy_96 | +0.664 [+0.529, +0.799] | 6.400e-13 |
| stage1_s1b_metricgan_sisdr_cs433 − teammate_A1_NoiseAug | balanced16_path_48 | +0.572 [+0.219, +0.929] | 8.290e-06 |
| stage1_s1b_metricgan_sisdr_cs433 − stage0_zeroshot_dns_cs433 | all_264 | +1.602 [+0.942, +2.441] | 2.477e-41 |
| stage1_s1b_metricgan_sisdr_cs433 − stage0_zeroshot_dns_cs433 | pathological_168 | +1.976 [+0.954, +3.236] | 3.025e-26 |
| stage1_s1b_metricgan_sisdr_cs433 − stage0_zeroshot_dns_cs433 | healthy_96 | +0.947 [+0.627, +1.353] | 6.026e-17 |
| stage1_s1b_metricgan_sisdr_cs433 − stage0_zeroshot_dns_cs433 | balanced16_path_48 | +1.818 [+0.561, +3.326] | 9.232e-11 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E1_FT | all_264 | +0.847 [+0.728, +0.977] | 1.897e-36 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E1_FT | pathological_168 | +0.832 [+0.653, +1.023] | 2.501e-23 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E1_FT | healthy_96 | +0.873 [+0.719, +1.006] | 7.907e-15 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E1_FT | balanced16_path_48 | +0.849 [+0.460, +1.246] | 1.198e-10 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E2b_HealthyKD | all_264 | +1.000 [+0.865, +1.168] | 1.859e-36 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E2b_HealthyKD | pathological_168 | +1.021 [+0.852, +1.216] | 1.303e-24 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E2b_HealthyKD | healthy_96 | +0.964 [+0.743, +1.169] | 1.520e-13 |
| stage2_s2b_dynonly_mg_cs433 − teammate_E2b_HealthyKD | balanced16_path_48 | +1.092 [+0.598, +1.635] | 4.077e-11 |
| stage2_s2b_dynonly_mg_cs433 − teammate_A1_NoiseAug | all_264 | +0.816 [+0.694, +0.953] | 2.780e-35 |
| stage2_s2b_dynonly_mg_cs433 − teammate_A1_NoiseAug | pathological_168 | +0.823 [+0.643, +1.016] | 2.096e-22 |
| stage2_s2b_dynonly_mg_cs433 − teammate_A1_NoiseAug | healthy_96 | +0.805 [+0.648, +0.955] | 1.252e-14 |
| stage2_s2b_dynonly_mg_cs433 − teammate_A1_NoiseAug | balanced16_path_48 | +0.819 [+0.443, +1.206] | 3.629e-10 |
| stage2_s2b_dynonly_mg_cs433 − stage0_zeroshot_dns_cs433 | all_264 | +1.777 [+1.105, +2.635] | 4.707e-41 |
| stage2_s2b_dynonly_mg_cs433 − stage0_zeroshot_dns_cs433 | pathological_168 | +2.171 [+1.126, +3.455] | 3.166e-27 |
| stage2_s2b_dynonly_mg_cs433 − stage0_zeroshot_dns_cs433 | healthy_96 | +1.088 [+0.770, +1.508] | 1.495e-15 |
| stage2_s2b_dynonly_mg_cs433 − stage0_zeroshot_dns_cs433 | balanced16_path_48 | +2.064 [+0.738, +3.631] | 1.350e-13 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E1_FT | all_264 | +0.872 [+0.754, +1.002] | 2.864e-37 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E1_FT | pathological_168 | +0.853 [+0.683, +1.046] | 7.172e-24 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E1_FT | healthy_96 | +0.906 [+0.750, +1.042] | 4.058e-15 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E1_FT | balanced16_path_48 | +0.877 [+0.483, +1.282] | 1.052e-10 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E2b_HealthyKD | all_264 | +1.026 [+0.889, +1.197] | 8.711e-37 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E2b_HealthyKD | pathological_168 | +1.042 [+0.870, +1.242] | 1.201e-24 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E2b_HealthyKD | healthy_96 | +0.997 [+0.787, +1.199] | 7.208e-14 |
| stage3_s3b_enroll_film_cs433_blind − teammate_E2b_HealthyKD | balanced16_path_48 | +1.121 [+0.619, +1.682] | 3.537e-11 |
| stage3_s3b_enroll_film_cs433_blind − teammate_A1_NoiseAug | all_264 | +0.842 [+0.717, +0.979] | 2.577e-36 |
| stage3_s3b_enroll_film_cs433_blind − teammate_A1_NoiseAug | pathological_168 | +0.843 [+0.668, +1.037] | 4.946e-23 |
| stage3_s3b_enroll_film_cs433_blind − teammate_A1_NoiseAug | healthy_96 | +0.838 [+0.680, +0.984] | 4.975e-15 |
| stage3_s3b_enroll_film_cs433_blind − teammate_A1_NoiseAug | balanced16_path_48 | +0.847 [+0.466, +1.237] | 3.223e-10 |
| stage3_s3b_enroll_film_cs433_blind − stage0_zeroshot_dns_cs433 | all_264 | +1.802 [+1.136, +2.661] | 4.223e-41 |
| stage3_s3b_enroll_film_cs433_blind − stage0_zeroshot_dns_cs433 | pathological_168 | +2.192 [+1.144, +3.486] | 3.278e-27 |
| stage3_s3b_enroll_film_cs433_blind − stage0_zeroshot_dns_cs433 | healthy_96 | +1.121 [+0.803, +1.533] | 1.289e-15 |
| stage3_s3b_enroll_film_cs433_blind − stage0_zeroshot_dns_cs433 | balanced16_path_48 | +2.093 [+0.763, +3.660] | 1.350e-13 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E1_FT | all_264 | +0.885 [+0.763, +1.012] | 1.373e-37 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E1_FT | pathological_168 | +0.864 [+0.696, +1.055] | 9.277e-24 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E1_FT | healthy_96 | +0.921 [+0.770, +1.055] | 1.409e-15 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E1_FT | balanced16_path_48 | +0.893 [+0.497, +1.303] | 1.546e-10 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E2b_HealthyKD | all_264 | +1.038 [+0.905, +1.207] | 3.079e-37 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E2b_HealthyKD | pathological_168 | +1.053 [+0.879, +1.250] | 1.221e-24 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E2b_HealthyKD | healthy_96 | +1.013 [+0.808, +1.206] | 2.344e-14 |
| stage3_s3b_enroll_film_cs433_matched − teammate_E2b_HealthyKD | balanced16_path_48 | +1.137 [+0.633, +1.687] | 3.537e-11 |
| stage3_s3b_enroll_film_cs433_matched − teammate_A1_NoiseAug | all_264 | +0.854 [+0.733, +0.992] | 1.695e-36 |
| stage3_s3b_enroll_film_cs433_matched − teammate_A1_NoiseAug | pathological_168 | +0.854 [+0.678, +1.049] | 7.338e-23 |
| stage3_s3b_enroll_film_cs433_matched − teammate_A1_NoiseAug | healthy_96 | +0.854 [+0.701, +0.999] | 2.396e-15 |
| stage3_s3b_enroll_film_cs433_matched − teammate_A1_NoiseAug | balanced16_path_48 | +0.863 [+0.480, +1.257] | 7.231e-10 |
| stage3_s3b_enroll_film_cs433_matched − stage0_zeroshot_dns_cs433 | all_264 | +1.815 [+1.148, +2.676] | 3.080e-41 |
| stage3_s3b_enroll_film_cs433_matched − stage0_zeroshot_dns_cs433 | pathological_168 | +2.202 [+1.144, +3.502] | 5.218e-27 |
| stage3_s3b_enroll_film_cs433_matched − stage0_zeroshot_dns_cs433 | healthy_96 | +1.137 [+0.822, +1.543] | 5.935e-16 |
| stage3_s3b_enroll_film_cs433_matched − stage0_zeroshot_dns_cs433 | balanced16_path_48 | +2.109 [+0.766, +3.679] | 2.345e-13 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E1_FT | all_264 | +0.868 [+0.748, +0.996] | 1.587e-37 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E1_FT | pathological_168 | +0.844 [+0.673, +1.032] | 1.363e-23 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E1_FT | healthy_96 | +0.910 [+0.757, +1.042] | 1.079e-15 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E1_FT | balanced16_path_48 | +0.873 [+0.481, +1.275] | 9.232e-11 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E2b_HealthyKD | all_264 | +1.022 [+0.887, +1.188] | 2.692e-37 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E2b_HealthyKD | pathological_168 | +1.033 [+0.864, +1.230] | 1.071e-24 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E2b_HealthyKD | healthy_96 | +1.002 [+0.794, +1.198] | 2.700e-14 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_E2b_HealthyKD | balanced16_path_48 | +1.116 [+0.615, +1.666] | 3.537e-11 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_A1_NoiseAug | all_264 | +0.837 [+0.715, +0.972] | 1.273e-36 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_A1_NoiseAug | pathological_168 | +0.834 [+0.660, +1.024] | 8.589e-23 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_A1_NoiseAug | healthy_96 | +0.843 [+0.690, +0.994] | 1.495e-15 |
| stage3_s3b_enroll_film_cs433_mismatched − teammate_A1_NoiseAug | balanced16_path_48 | +0.842 [+0.467, +1.230] | 2.860e-10 |
| stage3_s3b_enroll_film_cs433_mismatched − stage0_zeroshot_dns_cs433 | all_264 | +1.798 [+1.136, +2.659] | 1.601e-41 |
| stage3_s3b_enroll_film_cs433_mismatched − stage0_zeroshot_dns_cs433 | pathological_168 | +2.183 [+1.139, +3.471] | 3.573e-27 |
| stage3_s3b_enroll_film_cs433_mismatched − stage0_zeroshot_dns_cs433 | healthy_96 | +1.125 [+0.814, +1.534] | 3.894e-16 |
| stage3_s3b_enroll_film_cs433_mismatched − stage0_zeroshot_dns_cs433 | balanced16_path_48 | +2.088 [+0.768, +3.645] | 9.948e-14 |
| stage2_s2b_dynonly_mg_cs433 − stage1_s1b_metricgan_sisdr_cs433 | all_264 | +0.175 [+0.130, +0.217] | 6.826e-31 |
| stage2_s2b_dynonly_mg_cs433 − stage1_s1b_metricgan_sisdr_cs433 | pathological_168 | +0.195 [+0.136, +0.247] | 9.827e-20 |
| stage2_s2b_dynonly_mg_cs433 − stage1_s1b_metricgan_sisdr_cs433 | healthy_96 | +0.141 [+0.062, +0.201] | 1.578e-12 |
| stage2_s2b_dynonly_mg_cs433 − stage1_s1b_metricgan_sisdr_cs433 | balanced16_path_48 | +0.247 [+0.152, +0.354] | 4.196e-08 |
| stage3_s3b_enroll_film_cs433_matched − stage2_s2b_dynonly_mg_cs433 | all_264 | +0.038 [+0.024, +0.054] | 4.181e-14 |
| stage3_s3b_enroll_film_cs433_matched − stage2_s2b_dynonly_mg_cs433 | pathological_168 | +0.032 [+0.016, +0.048] | 1.898e-07 |
| stage3_s3b_enroll_film_cs433_matched − stage2_s2b_dynonly_mg_cs433 | healthy_96 | +0.049 [+0.025, +0.084] | 9.215e-09 |
| stage3_s3b_enroll_film_cs433_matched − stage2_s2b_dynonly_mg_cs433 | balanced16_path_48 | +0.045 [+0.023, +0.064] | 7.593e-04 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_blind | all_264 | +0.013 [+0.003, +0.022] | 2.216e-04 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_blind | pathological_168 | +0.011 [-0.002, +0.025] | 2.297e-02 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_blind | healthy_96 | +0.016 [+0.007, +0.027] | 8.159e-04 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_blind | balanced16_path_48 | +0.016 [-0.003, +0.040] | 3.204e-01 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_mismatched | all_264 | +0.017 [+0.005, +0.027] | 6.042e-06 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_mismatched | pathological_168 | +0.020 [+0.004, +0.037] | 7.297e-04 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_mismatched | healthy_96 | +0.011 [-0.002, +0.023] | 1.716e-03 |
| stage3_s3b_enroll_film_cs433_matched − stage3_s3b_enroll_film_cs433_mismatched | balanced16_path_48 | +0.021 [-0.007, +0.050] | 2.265e-01 |
