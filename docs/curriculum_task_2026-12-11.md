# 任务说明 · 渐进式训练（Curriculum）扩展

2026-12-11 · 给 VS Code 中的 Claude Code 执行

## 0. 背景与目标

项目说明的主描述要求 "gradually introducing more challenging speech samples, noise conditions, and pathological voice characteristics"，本轮 KD 实验还没覆盖这一点。本任务在现有训练入口上加入课程式数据调度，检验：

- **C1**：只用监督损失（同 E1 FT），按“由易到难”喂数据，能否比 E1 在 PVQD 病理组更好，或在 VB 上遗忘更少？
- **C2**：在 E2b（PVQD 监督 + 健康 KD，β=1）上加同样的课程，能否在保住 VB 的同时缩小与 FT 的 PVQD 差距（目前 −0.19 dB）？

对照组直接复用已有的 E1 FT、E2b β=1（3 seed，已锁定 checkpoint），**不重跑**。

> 注意：PVQD test 已读过。本扩展属于锁定后的追加实验，选模只用 PVQD val（+ VB dev 门槛同 E2b），在报告和 experiment_design.md 中标为"锁定后扩展"，与 6.2b 排名分开汇报。

## 1. 难度定义

每条 PVQD **train** 语音一个难度分数，用 **E0 Teacher 在该条上的增强后 SI-SDR**（越高越容易）。理由：直接衡量"对当前模型来说难不难"，同时综合了 SNR、噪声类型和病理程度；与 KD 方向自然契合。

- 先跑一次 E0 对 PVQD train 1,230 条的推理 + 评分（复用现有评估脚本，只算 SI-SDR 即可），存为 `curriculum-<日期>/difficulty_train.csv`（filename, speaker_id, diag_group, snr, teacher_si_sdr）。
- 顺便输出难度分布的简单统计：按 diag_group（healthy/pathological）和 SNR 分档的 teacher_si_sdr 均值，确认分数确实反映了"病理更难、低 SNR 更难"。

## 2. 课程调度（competence-based pacing）

- 按 teacher_si_sdr 从高到低排序。
- 第 e 个 epoch（e = 1..5）可用的样本池 = 最容易的前 p(e) 比例：p = [0.4, 0.6, 0.8, 1.0, 1.0]。
- **每个 epoch 的步数与 E1 完全相同**（1,230/4 ≈ 308 步）：池子小于 1,230 条时，在池内有放回采样补足，保证总训练步数、学习率、EMA 等全部与 E1/E2b 一致，只改变数据顺序与分布。
- 池内顺序每个 epoch 用 seed 打乱（不严格按难度逐条递增，避免 batch 内过于同质）。
- C2 的健康 KD batch（VB train noisy）**不做课程**，保持与 E2b 相同的采样。

## 3. 实现要求

- 在 `combo-20261210/code` 的训练入口基础上加一个参数，例如 `--curriculum difficulty_train.csv --pacing 0.4,0.6,0.8,1.0,1.0`；不传该参数时行为必须与原实现逐位等价（同 seed 下第一个 batch 的文件名和 loss 一致，写一个短测验证）。
- 实现为自定义 Sampler / 每 epoch 重建 DataLoader 均可；注意 Lightning 下每 epoch 重新采样要生效（`reload_dataloaders_every_n_epochs=1` 或在 sampler 的 `set_epoch` 里处理）。
- 日志里每个 epoch 记录：池大小、池内 teacher_si_sdr 的最小值/均值、实际用到的不重复样本数。
- 其余设置全部沿用：Adam 1e-5、batch 4、5 epochs、ema_decay 0.99、Teacher 隔离（3.1 节）、raw/EMA 双评估、离线全量 val 选模（病理 SI-SDR 最高，健康组相对 E0 下降 ≤ 0.5 dB）。
- 新批次目录：`/scratch/kuwang/CS433-Project/curriculum-<日期>/`，结构与 combo 批次一致。

## 4. 运行顺序

1. E0 跑 train 难度分数 → 检查分布统计。
2. 短测（约 10 个 batch）：C1 与 C2 各一次，检查 sampler 池大小随 epoch 变化、Teacher 冻结、checkpoint 正常保存；另做"不传 curriculum 参数时与原实现等价"检查。
3. C1 × seed 433/434/435，C2 × seed 433/434/435（每次约 35 分钟，能并行就并行）。
4. 每个 run：PVQD val 选模 → VB dev（C2 需要）→ VB test → PVQD test → LibriSpeech+WHAM! held-out。
5. `scripts/sync_kuma.sh <批次目录>` 同步回本地。

## 5. 输出

- `results/kuma/curriculum-<日期>/curriculum_summary.md`，包含：
  - PVQD test：All / Healthy / Pathological 四指标（均值 ± std，3 seed），与 E1、E2b 并列。
  - 配对 bootstrap（按说话人，1,000 次）95% CI：C1 − E1、C2 − E2b、C2 − E1，病理和健康两个子集，SI-SDR 与 eSTOI。
  - VB test 与 held-out 集的 SI-SDR Δ E0（逐 seed + 均值 ± std）。
  - 病理组按诊断类别的 SI-SDR（同 test_summary.md 的格式）。
  - 难度分布统计表（第 1 步）。
- 在 `docs/experiment_design.md` 新增 **6.2d 渐进式训练扩展**：设计一句话、上述关键数字、结论（是否有收益、CI 是否含 0），并标注"锁定后扩展，不参与 6.2b 排名"。

## 6. 判定标准（先写下，避免事后挑）

- C1 有收益：PVQD 病理 SI-SDR 的 C1 − E1 的 95% CI 下界 > 0，或 VB test Δ E0 比 E1 好 ≥ 0.5 dB 且 PVQD 病理不显著变差。
- C2 有收益：C2 − E2b 病理 CI 下界 > 0，且 VB test Δ E0 不比 E2b 差超过 0.2 dB。
- 否则如实报告为负结果。

## 7. 不要做

- 不改 E0/E1/E2b 等已锁定结果，不重跑它们。
- 不根据 PVQD test 结果调 pacing 或换难度定义；如需调参，只看 PVQD val / VB dev，并在文档中记录。
- 不把音频或 checkpoint 放进 git 仓库。
