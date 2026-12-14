# Balanced 16-speaker PVQD–CHiME test subset

4 healthy M + 4 healthy F + 4 pathological M + 4 pathological F, 6 clips each (96 clips). Picked from the existing test split (healthy M has only 4 speakers, so 4 per cell). Rule: speakers with all 6 clips, sorted by id, numpy default_rng(433) draws 4 per cell. No retraining: same checkpoints and per-utterance scores as test-20261210, re-aggregated. 3-seed mean per clip; CIs: speaker-level paired bootstrap, 1000 draws.

Speakers: BL14 (HM, healthy), LA9022 (HM, healthy), SJ5017 (HM, healthy), SJ5019 (HM, healthy), SJ5003 (HF, healthy), Sj30006 (HF, healthy), Sj4004 (HF, healthy), Sj5001 (HF, healthy), NYU1023 (PM, lesion_structural), PT048 (PM, paralysis_paresis), PT061 (PM, atrophy), PT087 (PM, paralysis_paresis), LA7008 (PF, disorder_unspecified), LA8001 (PF, disorder_unspecified), NYU1007 (PF, lesion_structural), PT027 (PF, paralysis_paresis)

## SI-SDR (dB) and healthy–pathological gap

| Method | All | Healthy | Pathological | Gap H−P [95% CI] | eSTOI path | PESQC2 path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Noisy | 3.81 | 3.53 | 4.08 | -0.55 [-2.60, 1.53] | 0.539 | 1.73 |
| E0 Teacher | 9.22 | 11.38 | 7.06 | 4.32 [-0.76, 10.09] | 0.664 | 2.16 |
| E1 FT | 13.12 | 14.10 | 12.14 | 1.96 [-0.88, 4.82] | 0.747 | 2.60 |
| E2 KD α=0.25 | 12.68 | 13.81 | 11.55 | 2.26 [-0.66, 5.70] | 0.743 | 2.64 |
| KD α=0.10 | 13.03 | 14.03 | 12.02 | 2.01 [-0.59, 4.97] | 0.746 | 2.62 |
| KD α=0.50 | 11.25 | 12.93 | 9.57 | 3.37 [-0.46, 7.81] | 0.719 | 2.49 |
| E1b L2-SP | 12.97 | 13.94 | 12.00 | 1.94 [-0.76, 4.91] | 0.742 | 2.63 |
| E2b healthy KD β=1 | 12.93 | 13.97 | 11.90 | 2.07 [-0.63, 5.09] | 0.743 | 2.61 |
| α=0.10+β=1 (exploratory) | 12.83 | 13.94 | 11.73 | 2.21 [-0.68, 5.28] | 0.742 | 2.61 |
| C1 FT+curriculum (exploratory) | 13.15 | 14.13 | 12.18 | 1.96 [-0.63, 4.62] | 0.751 | 2.63 |
| C2 E2b+curriculum (exploratory) | 12.96 | 14.04 | 11.88 | 2.16 [-0.57, 4.91] | 0.744 | 2.61 |
| A1 FT+noise aug (exploratory) | 13.19 | 14.22 | 12.17 | 2.05 [-0.54, 4.91] | 0.752 | 2.64 |
| A2 E2b+noise aug (exploratory) | 13.02 | 14.11 | 11.93 | 2.18 [-0.66, 5.14] | 0.747 | 2.62 |

## Paired differences, SI-SDR (dB) [95% CI]

| Comparison | Pathological | Healthy |
| --- | ---: | ---: |
| E1 FT − E0 Teacher | +5.082 [+2.473, +7.851] | +2.722 [+1.089, +4.490] |
| E2b healthy KD β=1 − E0 Teacher | +4.839 [+2.286, +7.455] | +2.588 [+1.193, +4.077] |
| E2 KD α=0.25 − E1 FT | -0.587 [-0.931, -0.256] | -0.288 [-0.735, +0.083] |
| KD α=0.10 − E1 FT | -0.116 [-0.195, -0.046] | -0.068 [-0.207, +0.044] |
| KD α=0.50 − E1 FT | -2.574 [-4.376, -1.093] | -1.168 [-2.122, -0.236] |
| E1b L2-SP − E1 FT | -0.144 [-0.207, -0.087] | -0.163 [-0.262, -0.072] |
| E2b healthy KD β=1 − E1 FT | -0.243 [-0.505, -0.021] | -0.134 [-0.394, +0.158] |
| α=0.10+β=1 (exploratory) − E1 FT | -0.415 [-0.821, -0.096] | -0.165 [-0.560, +0.193] |
| C1 FT+curriculum (exploratory) − E1 FT | +0.035 [-0.019, +0.077] | +0.033 [+0.001, +0.065] |
| C2 E2b+curriculum (exploratory) − E2b healthy KD β=1 | -0.016 [-0.077, +0.037] | +0.075 [+0.028, +0.129] |
| A1 FT+noise aug (exploratory) − E1 FT | +0.030 [-0.017, +0.083] | +0.117 [+0.009, +0.247] |
| A2 E2b+noise aug (exploratory) − E2b healthy KD β=1 | +0.028 [-0.047, +0.074] | +0.143 [-0.059, +0.375] |
