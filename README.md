# CS433 Project 2：病理语音增强（KD / MoE）

## 当前进度（2026-12-09）

- GNoto 的全量 Baseline 逐条分数已导出，并按 PVQD-CHiME 正式 test split 的 264 条重新汇总。结果表、来源和待补项见 [GNoto Baseline 核对记录](docs/gnoto_baseline_2026-12-09.md)。
- GNoto 上正式 test 的 clean、noisy 和 enhanced 各 264 条，文件名已逐条核对。下一步按项目说明复用现有音频补算 PESQC2 和 fwSSNR，再核对 VoiceBank-DEMAND Baseline。

## 文件夹结构

```
P2/
├── README.md
├── baseline_batch.py                  Baseline 批量推理与评分脚本
├── requirements-kuma-lock.txt         Kuma 环境依赖清单
├── checkpoints/
│   └── epoch=318-pesq=0.00.ckpt       本地 Teacher 权重
├── data/
│   ├── archives/
│   │   ├── pvqd_enh_chime.zip        PVQD-CHiME 原始音频压缩包
│   │   └── splits_clean.zip          划分归档包
│   └── splits/pvqd_chime/             全组共用的 CSV、划分规则与统计
├── docs/
│   ├── group_message_2026-12-04.md    数据划分同步消息
│   └── gnoto_baseline_2026-12-09.md   Baseline 结果和待补项
├── results/gnoto/
│   └── gnoto-baseline-reports.tar.gz  GNoto 原始结果导出包
└── scripts/data/
    └── make_pvqd_split.py             复现说话人划分
```

正式划分使用 [PVQD-CHiME split](data/splits/pvqd_chime/README.md)，固定 seed 433。Train 为 206 人 / 1,230 条，val 为 45 人 / 269 条，test 为 45 人 / 264 条。

CSV 列：filename, speaker_id, diagnosis, diag_group, gender。clean 和 noisy 文件名一致，同一份 CSV 两边通用。
VoiceBank-DEMAND 用官方划分。

复现划分：
```
python scripts/data/make_pvqd_split.py --demographics Demographics.xlsx \
    --audio_dir <.../pvqd_enh_chime/audio/tt/clean> --out_dir data/splits/pvqd_chime
```
