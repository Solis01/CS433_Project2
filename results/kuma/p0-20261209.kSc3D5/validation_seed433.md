# P2 · Kuma Validation 对照

PVQD–CHiME validation 共 269 条，45 位说话人。Healthy 为 96 条、16 人，Pathological 为 173 条、29 人。
每组在五个 epoch 的 raw 和 EMA 共十个候选中选模。Healthy 平均 SI-SDR 相对 E0 最多下降 0.5 dB，在满足条件的候选中优先选 Pathological SI-SDR 最高者。

| 组 | Seed | Checkpoint / 权重 | 全部 SI-SDR | 全部 eSTOI | Healthy SI-SDR | Healthy Δ E0 | Pathological SI-SDR | Pathological eSTOI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 Teacher | — | Pretrained / EMA | 9.702 | 0.672 | 10.922 | +0.000 | 9.025 | 0.640 |
| E1 FT | 433 | epoch-004 / RAW | 13.220 | 0.722 | 13.050 | +2.128 | 13.314 | 0.699 |
| E2 KD | 433 | epoch-004 / RAW | 12.853 | 0.718 | 12.793 | +1.871 | 12.886 | 0.695 |
