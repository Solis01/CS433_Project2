# `moe_lora_storm` — PEFT (LoRA / LoRA-MoE), Domain-Gated Anti-Forgetting, Dynamic Noise Aug & WavLM-FiLM on StoRM (`NCSN++M`)

本目录包含基于 `sp-uhh/storm`（`NCSN++M` 预测式底座，27.34M 参数）的参数高效微调、多域抗遗忘路由、在线动态噪声增强与嗓音先验条件化实验代码与全组统一 `seed=433` 官方 4 指标结果。

> **说明**：根目录原有的 `../storm/` 保留为队友 KD 路线依赖的原版 StoRM 代码，本目录将扩展后的 `sgmse/`（新增 `lora.py`、`lora_moe.py`、`s3_gated.py`、`compose.py`、`data_aug.py`、`voice_film.py`）、训练/评测脚本、SLURM 作业及官方结果独立存放，互不冲突。

## 目录结构

```text
moe_lora_storm/
├── sgmse/                                 # 扩展后的 StoRM 源码（含 LoRA / MoE / DomainGate / DataAug / WavLM-FiLM）
├── train_finetune.py                      # EXP02 全参微调基线
├── train_lora.py                          # EXP03 参数高效 LoRA 微调 (all_r4, 429k = 1.57%)
├── train_lora_moe.py                      # EXP04 VBD 多专家动态 LoRA-MoE (soft / top2)
├── train_exp05_s3_gated.py                # EXP05 软合并与门控探索
├── train_exp07_voice_film.py              # EXP07C WavLM-FiLM + 动态混噪 + 复合损失
├── train_exp08_da.py                      # EXP08 DA1 在线动态 CHiME-3 tr 噪声增强
├── scripts/
│   ├── exp06_train_domain_gate.py         # EXP06 三域门控路由器训练
│   ├── exp06_eval_o1_o2.py                # O1-3Way 并联域路由推理与评测
│   ├── exp07_extract_wavlm_cache.py       # 冻结 WavLM-base 浅层特征提取
│   ├── prepare_pvqd_cs433.py              # 由 ../data/splits/pvqd_chime/ 生成本地 CS433 软链与清单
│   ├── eval_cs433_official.py             # 导师官方 4 指标评测脚本 (ESTOI/PESQC2/fwSSNR/SI-SDR + balanced16)
│   └── exp06_bootstrap_ci.py              # 10,000x 配对 Bootstrap 95% CI + Wilcoxon 检验
├── jobs/                                  # EPFL Kuma SLURM 作业脚本（cs433_wave1/2/eval + EXP04 VBD-MoE）
├── results/cs433_official_metrics/        # 全组统一 seed=433 官方 4 指标逐条 CSV、balanced16 与汇总报告
│   ├── summary_report.md                  # 完整 CS433 汇总表（含 balanced16 与 Bootstrap CI）
│   ├── summary_pvqd_status.csv            # Pathological (168) vs Healthy (96) 细分
│   ├── summary_pvqd_balanced16.csv        # 共享 16 人均衡子集 (4M+4F 健康 vs 4M+4F 病理)
│   ├── summary_pvqd_diag_group.csv        # 8 类诊断大类细分
│   └── paired_bootstrap_ci.json           # 配对 Bootstrap 95% CI
└── requirements-kuma-lock.txt             # Kuma Python 环境锁定清单
```

## 数据与权重准备（大文件不进 Git）

1. **数据集划分**：复用仓库根目录共享的 `../data/splits/pvqd_chime/pvqd_chime_{train,val,test}.csv`（`seed=433`：`tr 1230 / cv 269 / tt 264`）与 `../results/analysis/balanced16/balanced16_files.csv`（96 条）。
2. **原始音频与预训练权重**：
   - `pvqd_enh_chime`（16 kHz）、`VoiceBank-DEMAND`（16 kHz）、`Libri-CHiME3`（16 kHz）及 `CHiME-3` `tr` 专属 9 段 `CH5` 背景噪声放置于 `datasets/`（已 `.gitignore`）；
   - StoRM 预训练底座权重 `wsj0_chime3_ncsnppm.ckpt`（与队友 `epoch=318-pesq=0.00.ckpt` 一致）放置于 `checkpoints/`（已 `.gitignore`）。

## 复现入口（EPFL Kuma `mig24gb`）

```bash
cd moe_lora_storm
# 1. 在共享 seed=433 划分上训练 EXP02 / EXP03 / EXP08 / EXP07C
sbatch jobs/cs433_wave1_train.sbatch
# 2. 训练三域门控路由器并推理 O1-3Way 并联系统
sbatch jobs/cs433_wave2_zeroshot_and_o1.sbatch
# 3. 统一官方 4 指标 + balanced16 + 配对 Bootstrap CI 评测
sbatch jobs/cs433_eval_official.sbatch
```

完整结果与三路对照见 [`results/cs433_official_metrics/summary_report.md`](results/cs433_official_metrics/summary_report.md) 及仓库总报告 [`../docs/report/ym_report_zh.md`](../docs/report/ym_report_zh.md)。
