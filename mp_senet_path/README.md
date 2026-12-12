# `mp_senet_path` — Voice-Conditioned MP-SENet (Magnitude-Phase Decoupling + Dynamic CHiME-3 Aug + Voice-FiLM)

本目录实现面向低资源病理语音增强的轻量级幅度-相位解耦新架构 **Voice-Conditioned MP-SENet**（`2.26M–2.66M` 参数，仅 `NCSN++M` 底座 `27.34M` 的约 `1/10`），在全组统一 `seed=433` 划分与官方 4 指标下取得了全部路线的最高病理增强性能。

## 核心设计与递进路线

1. **Stage 0（零样本基线）**：修复官方 `MP-SENet` `batch_first=False` 轴错位问题（`src/model_wrapper.py`），在 `CS433` 划分下评测官方 `g_best_dns` 与 `g_best_vb` 零样本成绩。
2. **Stage 1（纯架构正面 PK，`S1B`）**：严格在 `1,230` 条静态 `PVQD-CHiME train` 上微调 `MP-SENet`（压缩幅度 + 包裹相位 + 复数 + 时域 `SI-SDR` + MetricGAN 复合损失），仅用 `2.26M` 参数即在病理组超越 27.34M `E1 FT` **`+0.64 dB` SI-SDR / `+0.65` PESQC2 / `+0.053` ESTOI**。
3. **Stage 2（在线动态 CHiME-3 混噪，`S2B_DynOnly`）**：仅用 `train` 1,230 条干净病理语音 + `tr` 专属 9 段 CHiME-3 `CH5` 背景噪声（严格排除 `cv/tt` 噪声段），在线随机 `SNR ∈ [-6, 14] dB` 合成，在病理组再净增 **`+0.20 dB`**（`p = 9.8e-20`）。
4. **Stage 3B（临床 3 秒嗓音先验条件化，`Voice-Conditioned MP-SENet`）**：新增轻量 12 维临床声学特征 + 双支路 `VoiceProbe` + 零初始化有界 `FiLM`（+399.7k 参数，总计 `2.66M`），单一模型同时支持 **盲提取（Blind）** 与 **同患者异句 3 秒入组校准（Matched）**，在 `PVQD-test` 达到全量 **`14.38 dB`**、病理组 **`13.60 dB / ESTOI 0.7817 / PESQC2 3.257 / fwSSNR 14.25`**，且在 `Matched > Blind > Mismatched` 因果消融中显著成立。

## 目录结构

```text
mp_senet_path/
├── src/
│   ├── paths.py                   # 路径集中管理（支持通过 --manifest 切换划分）
│   ├── audio_utils.py             # 16 kHz 读写、RMS 归一化与精确 0 延迟 hop 对齐
│   ├── model_wrapper.py           # 修复 batch_first 轴对齐的 MPNet + BF16/SDPA 安全封装 + FiLM 接口
│   ├── datasets.py                # 静态数据集 + 严格说话人互斥断言
│   ├── losses.py                  # 复合声学损失（含 valid_len 掩码 SI-SDR）+ MetricGAN 判别器
│   ├── dynamic_aug.py             # 在线动态 CHiME-3 tr 噪声增强（零噪声/说话人泄漏）
│   ├── voice_probe.py             # 12 维临床发声特征 + VoiceProbeBranch + 零初始化 FiLM
│   └── enroll_dataset.py          # 同患者异句 3s 参考采样 + 单句说话人（如 PT123）盲模式回退
├── scripts/
│   ├── build_cs433_manifest.py    # 由 ../data/splits/pvqd_chime/ 生成并断言校验 pvqd_manifest_cs433.csv
│   ├── train_stage{1,2,3}.py      # Stage 1 / 2 / 3 训练入口
│   ├── infer_mpsenet.py           # Stage 0 / 1 / 2 整句推理
│   ├── infer_stage3.py            # Stage 3 Matched / Blind / Mismatched 推理
│   └── eval_cs433_official.py     # 官方 4 指标 + balanced16 + 与队友 E0/E1/E2b/A1 说话人级配对 CI
├── jobs/                          # EPFL Kuma SLURM 作业（stage{0,1,2,3}_cs433.sbatch，均支持 SMOKE=1）
├── tests/                         # 登录节点 CPU 单元测试（含 test_cs433_cpu.py）
├── results/cs433_official/        # 全部官方 4 指标逐条 CSV、balanced16 与汇总报告
│   ├── summary_report.md          # MP-SENet 官方 4 指标汇总（附与队友 E0/E1/E2b/A1 配对 Bootstrap CI）
│   ├── summary_pvqd_pathological.csv
│   ├── summary_pvqd_healthy.csv
│   ├── summary_balanced16.csv
│   ├── summary_diag_groups.csv
│   └── paired_ci_summary.csv
├── activate_mpsenet.sh            # Kuma 环境激活脚本
└── requirements-mpsenet-lock.txt  # Python 3.10 环境锁定清单
```

## 上游依赖与复现步骤

1. **拉取官方 `MP-SENet` 预训练底座**（因含独立 `.git` 与二进制权重，不随本仓库提交）：
   ```bash
   cd mp_senet_path
   mkdir -p external
   git clone https://github.com/yxlu-0102/MP-SENet.git external/MP-SENet
   ```
   确保 `external/MP-SENet/best_ckpt/{config.json,g_best_dns,g_best_vb}` 就绪。
2. **搭建虚拟环境、本地生成 `pvqd_manifest_cs433.csv` 并运行 CPU 单元测试**：
   ```bash
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python -r requirements-mpsenet-lock.txt
   .venv/bin/python scripts/build_cs433_manifest.py --pvqd_audio_dir /path/to/pvqd_enh_chime/audio/tt
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tests/test_cs433_cpu.py
   ```
3. **在 Kuma `mig24gb` 上依次提交（全流程支持 `SMOKE=1` 冒烟验证）**：
   ```bash
   sbatch jobs/stage0_cs433.sbatch          # ~5 min  零样本基线
   sbatch jobs/stage1_cs433.sbatch          # ~50 min Stage 1 静态微调 (可与 Stage 2 并行)
   sbatch jobs/stage2_cs433.sbatch          # ~75 min Stage 2 纯动态 CHiME-3 混噪
   sbatch jobs/stage3_cs433.sbatch          # ~55 min Stage 3B Voice-FiLM（依赖 Stage 2）
   ```

完整结果与三路对照见 [`results/cs433_official/summary_report.md`](results/cs433_official/summary_report.md) 及仓库总报告 [`../docs/report/ym_report_zh.md`](../docs/report/ym_report_zh.md)。
