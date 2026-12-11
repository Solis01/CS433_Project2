# 任务说明 · 噪声数据增强（Noise Augmentation）扩展

2026-12-11 · 给 VS Code 中的 Claude Code 执行

## 0. 背景与目标

项目说明新增的参考文献 Hou, Hermann & Kodrasi, *Data Augmentation for Pathological Speech Enhancement*（arXiv 2602.14671，EUSIPCO 2026，学姐本人的工作）发现：用同一个 CR 模型、CHiME3 噪声、SNR U[−6, 14] dB，**给每条干净语音多配几份噪声（最多 400%）是最有效、最稳定的增强**，但病理/健康差距仍然存在。我们的 PVQD–CHiME 训练集每条干净语音只配了一次噪声，相当于她论文里的无增强基线。

本任务检验：

- **A1**：FT + 噪声增强，能否超过 E1 FT 在 PVQD 病理组的表现？
- **A2**：E2b（β=1）+ 噪声增强，能否在保住 VB 的同时缩小与 FT 的病理组差距（目前 −0.19 dB）？

对照组直接复用已锁定的 E1 FT、E2b β=1（3 seed），**不重跑**。

> PVQD test 已读过。本扩展属于锁定后追加实验，选模只用 PVQD val，在报告和 experiment_design.md 中标为"锁定后扩展"，与 6.2b 排名分开汇报。

## 1. 第 0 步：确认数据来源（先做，做不到就停下来报告）

1. 在 Kuma（或学姐 Drive 的 code 文件夹）找到生成 PVQD–CHiME 的混合脚本（`create_data_noisetype_name.py` / `slurm_create_data.sh`）和 CHiME3 背景噪声（BUS、CAF、PED、STR）。查 `log_stats.txt` 等记录，弄清原始 tt 是用哪部分 CHiME 噪声、怎么截取噪声片段、怎么归一化响度的。
2. 新增的混合**必须沿用同一套流程**（同样的噪声类型集合、SNR U[−6, 14] dB、同样的片段截取和电平处理），只换随机种子。不要自己另写一套混合逻辑，除非原脚本拿不到；拿不到时先停下来告诉我，并说明打算怎么替代。
3. 如果 CHiME3 噪声在 Kuma 上没有、需要下载或授权，也先停下来报告。

## 2. 增强数据

- 只对 **PVQD train 的 1,230 条**干净语音做增强；val（269）和 test（264）保持原样，不动。
- 每条干净语音在原有 1 份 noisy 之外再生成 **3 份**：噪声类型从 4 类里随机选，噪声片段随机截取，SNR ~ U[−6, 14] dB，种子与原始生成不同（例如 seed 4331/4332/4333 各生成一份）。共 1,230 × 4 = **4,920 对**（400%，对应论文里最强的设置）。
- 文件名沿用原格式，带上噪声类型和 SNR（`..._noise=XXX_snr=YY.Y_augK.wav`），并输出清单 CSV：filename, clean_file, speaker_id, diag_group, noise_type, snr, aug_index（0 = 原始）。
- 输出统计：各噪声类型占比、SNR 分布，与原始 train 对比，确认分布一致。
- 新目录 `/scratch/kuwang/CS433-Project/augment-<日期>/`，按 StoRM 格式建 `tr`（增强后）/`cv`/`tt`（软链接到原始）。

## 3. 训练设置（只改训练数据）

**主设置：总步数与 E1/E2b 相同（约 1,540 步）。** 这样比较的是"噪声多样性"本身，而不是"训练更久"。

- 每 308 步（= 原来一个 epoch 的步数）记为一个"伪 epoch"，共 5 个，每个伪 epoch 结束保存 checkpoint，选模规则与原来完全一致（raw/EMA 双评估、离线全量 val、病理 SI-SDR 最高、健康组相对 E0 下降 ≤ 0.5 dB）。
- 数据从 4,920 对里随机抽（无放回、跨伪 epoch 连续，即总共大约用到 1.25 遍增强数据）。
- 其余全部沿用：Adam 1e-5、batch 4、ema_decay 0.99、Teacher 隔离、A2 的健康 KD batch 与 E2b 相同（β=1，不增强）。
- 新代码以参数形式加入（例如 `--train-list augment.csv --steps-per-epoch 308`）；不传时行为与原实现逐位等价，短测验证方法同 curriculum（前 10 个 batch 文件名一致，第 1 步 loss 一致）。

**可选探索：A1-long**（只跑 seed 433）：在增强数据上跑满 5 个真 epoch（约 6,150 步，4 倍训练量），对应论文里"增强 + 训练到收敛"的用法。只作探索，不参与判定。

## 4. 运行顺序

1. 第 0 步数据来源确认 → 生成增强数据 → 检查文件数（4,920）、clean/noisy 一一对应、噪声类型/SNR 分布。
2. 短测：不传新参数时与原实现等价；A1、A2 各跑约 10 步，确认读到的是增强清单。
3. A1 × seed 433/434/435，A2 × seed 433/434/435（每次约 35 分钟，能并行就并行）；时间允许再跑 A1-long。
4. 每个 run：PVQD val 选模 → VB dev → VB test → PVQD test → LibriSpeech+WHAM! held-out。
5. `scripts/sync_kuma.sh <批次目录>` 同步回本地。

## 5. 输出

- `results/kuma/augment-<日期>/augment_summary.md`：
  - 增强数据统计表（第 2 步）。
  - PVQD test：All / Healthy / Pathological 四指标（均值 ± std），与 E1、E2b 并列。
  - 配对 bootstrap（按说话人，1,000 次）95% CI：A1 − E1、A2 − E2b、A2 − E1，病理和健康，SI-SDR 与 eSTOI。
  - **病理/健康差距**（健康 SI-SDR − 病理 SI-SDR），与 E0（3.62）、E1（2.10）对比。
  - VB test、VB dev、held-out 的 SI-SDR Δ E0（逐 seed + 均值 ± std）。
  - 病理组按诊断类别的 SI-SDR；以及 PVQD test 按 SNR 四档（[−6,−1)、[−1,4)、[4,9)、[9,14]）的 SI-SDR，看增益集中在哪段 SNR。
- `docs/experiment_design.md` 新增 **6.2e 噪声增强扩展**：设计一句话、关键数字、按第 6 节判定的结论，标注"锁定后扩展，不参与 6.2b 排名"，并写明第 7 节的注意事项。

## 6. 判定标准（先写下，避免事后挑）

- **A1 有收益**：A1 − E1 病理 SI-SDR 的 95% CI 下界 > 0。
- **A2 有收益**：A2 − E2b 病理 SI-SDR 的 95% CI 下界 > 0，且 VB test Δ E0 不比 E2b 差超过 0.2 dB。
- **A2 追平 FT**（加分项）：A2 − E1 病理 SI-SDR 的 95% CI 含 0 或下界 > 0。
- 否则如实报告为负结果。差距缩小（第 5 节）只作描述，不作判定依据。

## 7. 注意事项（写进报告）

- **test 也是 CHiME 噪声。** 增强让模型见到更多同类噪声片段，PVQD test 上的收益可能部分来自"噪声域更熟悉"，而不是对病理语音本身更好。held-out（WHAM! 噪声）和 VB（DEMAND 噪声）可以部分区分这一点：如果只在 PVQD 上涨、外域不涨甚至更差，要照实写。
- 如果 CHiME 噪声录音在 train/test 之间本来就有重叠（4.2 节已提到很可能），增强会放大这种重叠的影响，报告里要说明。
- 不要用 PVQD test 结果调增强比例或步数；需要调的话只看 PVQD val / VB dev，并记录。

## 8. 不要做

- 不改、不重跑已锁定的 E0/E1/E2b 等结果。
- 不增强 val/test，不改动原始 PVQD–CHiME 文件。
- 不把音频或 checkpoint 放进 git 仓库（增强数据只留在 scratch）。
