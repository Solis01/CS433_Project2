# P2 · Kuma Validation 对照

PVQD–CHiME validation 共 269 条，45 位说话人。Healthy 为 96 条、16 人，Pathological 为 173 条、29 人。
每组在五个 epoch 的 raw 和 EMA 共十个候选中选模。Healthy 平均 SI-SDR 相对 E0 最多下降 0.5 dB，在满足条件的候选中优先选 Pathological SI-SDR 最高者。

| 组 | Seed | Checkpoint / 权重 | 全部 SI-SDR | 全部 eSTOI | Healthy SI-SDR | Healthy Δ E0 | Pathological SI-SDR | Pathological eSTOI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Teacher | — | Pretrained / EMA | 9.702 | 0.672 | 10.922 | +0.000 | 9.025 | 0.640 |
| E1 FT | 433 | epoch-004 / RAW | 13.220 | 0.722 | 13.050 | +2.128 | 13.314 | 0.699 |
| E2 KD | 433 | epoch-004 / RAW | 12.853 | 0.718 | 12.793 | +1.871 | 12.886 | 0.695 |
| E1 FT | 434 | epoch-004 / EMA | 13.207 | 0.720 | 13.044 | +2.122 | 13.297 | 0.697 |
| E2 KD | 434 | epoch-003 / RAW | 12.887 | 0.720 | 12.796 | +1.874 | 12.937 | 0.697 |
| E1 FT | 435 | epoch-003 / EMA | 13.190 | 0.720 | 13.045 | +2.122 | 13.270 | 0.697 |
| E2 KD | 435 | epoch-003 / RAW | 12.833 | 0.719 | 12.774 | +1.851 | 12.865 | 0.697 |

## 多 seed 汇总

- E1 FT 的 Pathological SI-SDR 为 13.294 ± 0.022 dB，Healthy 为 13.046 ± 0.003 dB。
- E2 KD 的 Pathological SI-SDR 为 12.896 ± 0.037 dB，Healthy 为 12.788 ± 0.012 dB。
- 逐 seed 配对的 E2 − E1 病理组 SI-SDR 差为 -0.398 ± 0.035 dB。

误差为跨 seed 的样本标准差。
