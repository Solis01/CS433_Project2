# GNoto Baseline 核对记录（2026-12-09）

## 已确认的结果

GNoto 全量运行的逐条分数覆盖了正式 PVQD-CHiME test split 的 **264/264 条**。可以直接复用这批分数。下表按文件名与正式 test CSV 匹配后，对每条语音的分数取算术平均。

| 测试子集 | 条数 | 输入 / 模型 | PESQ-WB ↑ | eSTOI ↑ | SI-SDR (dB) ↑ |
| --- | ---: | --- | ---: | ---: | ---: |
| 全部 | 264 | Noisy | 1.207 | 0.540 | 4.067 |
| 全部 | 264 | Pretrained CR | 1.538 | 0.713 | 10.439 |
| Healthy | 96 | Noisy | 1.163 | 0.570 | 4.275 |
| Healthy | 96 | Pretrained CR | 1.731 | 0.785 | 12.742 |
| Pathological | 168 | Noisy | 1.231 | 0.522 | 3.948 |
| Pathological | 168 | Pretrained CR | 1.427 | 0.672 | 9.124 |

Healthy 使用 CSV 中的 `diag_group=healthy`，Pathological 汇总其余诊断类别。

## 来源与核对方法

- 本地原始导出包见 [GNoto 结果压缩包](../results/gnoto/gnoto-baseline-reports.tar.gz)。全量结果在包内的 `results/baseline_tt_full_20261127_141229/scores.csv`，同目录的 `summary.txt` 将 checkpoint 记为 `restored.ckpt`。
- 全量 CSV 含 1,763 个唯一文件名，按 [PVQD-CHiME 划分](../data/splits/pvqd_chime/README.md) 对应 train 1,230 条、val 269 条、test 264 条。存档的全量摘要汇总了这三个集合。
- 核对时使用 `scores.csv` 的 `file` 匹配正式 test CSV 的 `filename`，只汇总匹配到的 test 行。12 条的 `baseline_tt_20261127_140517` 是小批量测试，其中 1 条属于正式 test。
- 本地已有 [Baseline 脚本](../baseline_batch.py)，但目前没有对过它和 GNoto 运行时脚本的版本，也没有核对 `restored.ckpt` 与本地 Teacher 权重的文件哈希。

## 待补项

1. **PVQD-CHiME。** 最新项目说明指定四项指标：ESTOI、PESQC2、fwSSNR、SI-SDR。GNoto 终端的文件名检查显示，正式 test 的 clean、noisy 和 enhanced 各 264/264。下一步复用这三套音频，为 Noisy 和 Pretrained CR 补算 [PESQC2](https://pypi.org/project/pesqc2/) 与 [pysepm fwSNRseg](https://github.com/schmiph2/pysepm/blob/master/pysepm/qualityMeasures.py)。上表的历史 PESQ-WB 来自旧评分口径，正式表的 PESQC2 列待重新评分。
2. **VoiceBank-DEMAND。** 此次导出仅验证了 PVQD-CHiME。沿用 VoiceBank-DEMAND 官方划分，核对是否已有 Baseline。
3. **Plain Fine-tuning 和 KD。** 本次归档未包含对应结果。先查已有训练入口和记录，然后在相同 Student 初始化、划分、训练预算和评估协议下做对比。
