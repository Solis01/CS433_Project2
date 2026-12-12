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

---

## YM 分支整合内容（PEFT / LoRA-MoE 域路由 + Voice-Conditioned MP-SENet）

在保留上述队友 KD 路线及根目录 `storm/` 100% 原样的前提下，`YM` 分支新增了两条严格对齐同一 `seed=433` 划分、同一 `balanced16` 性别均衡子集与同一官方 4 指标（`ESTOI / PESQC2 / pysepm.fwSNRseg / SI-SDR`）的并行研究：

- **[`moe_lora_storm/`](moe_lora_storm/README.md)**：`NCSN++M` 底座上的参数高效微调（`EXP03 LoRA`）、多专家 `VBD-MoE`（`EXP04`）、三域门控并联抗遗忘系统（`O1-3Way-DA1`，PVQD `13.53 dB` + VBD **`20.10 dB`**）、在线动态 CHiME-3 混噪（`EXP08 DA1`）与 3 秒 `WavLM-FiLM` 条件化（`EXP07C`，PVQD `13.75 dB`）。官方 4 指标结果见 [`moe_lora_storm/results/cs433_official_metrics/summary_report.md`](moe_lora_storm/results/cs433_official_metrics/summary_report.md)。
- **[`mp_senet_path/`](mp_senet_path/README.md)**：面向低资源病理语音增强的轻量级幅度-相位解耦新架构 **Voice-Conditioned MP-SENet**（`2.66M` 参数，仅 `NCSN++M` 的 1/10），结合在线动态 CHiME-3 混噪与零初始化双模式 `Voice-FiLM`，在 `PVQD-test` 达到全量 **`14.38 dB`**、病理组 **`13.60 dB` / `ESTOI 0.7817` / `PESQC2 3.257` / `fwSSNR 14.25`**，8 类诊断全第一。官方 4 指标结果见 [`mp_senet_path/results/cs433_official/summary_report.md`](mp_senet_path/results/cs433_official/summary_report.md)。
- **三路统一汇总报告（含 `balanced16` 对比）**：[`docs/report/ym_report_zh.md`](docs/report/ym_report_zh.md)（队友 KD 报告见 [`docs/report/kd_report_zh.md`](docs/report/kd_report_zh.md)）。
