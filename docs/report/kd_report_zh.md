# 病理语音增强的知识蒸馏实验报告

Dec 11, 2026 · @Kunyang

## 摘要

普通微调（FT）对病理语音的增强效果最好；在 PVQD 上做知识蒸馏（KD）赢不了它。把 KD 放到健康语音上（E2b），能保住 Teacher 的外域表现，病理组 SI-SDR 只损失 0.19 dB。

**研究问题。** 从一个预训练的预测式语音增强模型（Teacher）出发，用冻结 Teacher 的输出约束 Student，能否比普通微调更好地改善病理语音，同时保住健康语音的表现？

**主要结论**（PVQD–CHiME test，3 个 seed，配置在读取 test 之前锁定）：

- FT 把病理组 SI-SDR 从 9.12 dB（Teacher）提到 12.73 dB（+3.61 dB，95% CI \[+2.72, +4.61\]）。PVQD 健康说话人也提升 +2.09 dB，所以健康与病理之间的差距从 3.62 缩小到 2.10 dB。
- 所有正则化变体（PVQD 上 KD α = 0.10 / 0.25 / 0.50、L2-SP、健康 KD）在病理组都比 FT 略低，且差异显著。
- 在 VoiceBank–DEMAND 上，FT 比 Teacher 低 3.22 dB。PVQD 上的 KD 能挽回一部分，α 越大挽回越多，但 PVQD 上的代价也相应变大。
- 健康语音 KD（E2b，β = 1）几乎消除了 VoiceBank 上的下降（相对 Teacher −0.11 dB），病理组只比 FT 低 0.19 dB，是所有方法里权衡最好的。
- 在新的健康测试集（LibriSpeech + WHAM!）上，所有 Student 都比 Teacher 高约 1.1 dB，方法间差距不超过 0.1 dB（α = 0.50 除外）。因此 VoiceBank 上的下降对应的是特定的噪声与录音域（DEMAND），而不是健康语音整体上的遗忘。

另外做了渐进式训练（训练数据由易到难，在主配置锁定后追加），无论加在 FT 还是 E2b 上都没有收益。

## 方法

所有方法都从同一个预训练模型开始微调，只有损失函数不同。Teacher 和 Student 架构相同：StoRM 的预测式 NCSN++M U-Net（denoiser-only，即“CR”模型），在 WSJ0–CHiME3 上训练，由学姐提供。Student 用 Teacher 的 EMA 权重初始化；Teacher 冻结，不进入 Student 的 optimizer 和 EMA。

设 Y、X 为同一段 PVQD 音频的 noisy 与 clean 频谱，f\_S、f\_T 为 Student 与 Teacher，ℓ 为 StoRM 的 MSE（每样本平方误差之和乘 1/2，再对 batch 取平均）。

```latex
\mathcal{L} = (1-\alpha)\,\ell\big(f_S(Y_p), X_p\big) + \alpha\,\ell\big(f_S(Y_p), f_T(Y_p)\big) + \beta\,\ell\big(f_S(Y_h), f_T(Y_h)\big) + \lambda\,\lVert\theta_S - \theta_0\rVert^2
```

| 方法 | 损失项 | 作用 |
| --- | --- | --- |
| E0 Teacher | 无（预训练） | 起点 |
| E1 FT | 只用监督损失（α = β = λ = 0） | 只用 PVQD 标签适配 |
| E2 KD | PVQD 输入上 α = 0.25 | 主 KD 设置 |
| KD 消融 | α = 0.10、0.50 | KD 权重曲线 |
| E1b L2-SP | λ = 2.685 | 检验 KD 是否只是普通的“拉回初始权重” |
| E2b 健康 KD | VoiceBank–DEMAND noisy 输入 Y\_h 上 β = 1 | 只在健康语音上蒸馏 |
| 组合（探索性） | α = 0.10 且 β = 1 | 检验两种 KD 是否互补 |

在 PVQD 输入上，Teacher 的输出比 clean 目标差，所以 PVQD 上的 KD 本质是“往 Teacher 拉”的正则。L2-SP 是对应的对照组：λ 经过校准，使其惩罚项在训练初期与 α·L\_KD 同量级。E2b 则每步额外取一个健康 noisy batch 做蒸馏，让 Student 在没有病理标签的数据上保持 Teacher 的行为。β 在独立的 VoiceBank dev（说话人 p226、p287）上从 {1, 10, 50} 中选出。

**训练设置。** Adam，学习率 1e-5，batch size 4，5 个 epoch（约 1,540 步），Student EMA decay 0.99，每个方法都跑 seed 433/434/435。

**渐进式训练（锁定后扩展）。** 按项目说明中“逐步引入更难样本”的建议，另加两组只改数据顺序的实验。每条 PVQD 训练语音用 Teacher 在该条上的增强后 SI-SDR 打分（越高越容易）。第 1–5 个 epoch 只从最容易的 40% / 60% / 80% / 100% / 100% 中取样（492 / 738 / 984 / 1,230 / 1,230 条）。每个 epoch 先完整覆盖样本池，余下步数在池内有放回补足，所以步数、学习率和 EMA 与 E1、E2b 完全相同。**C1** 在 FT 上加这个课程；**C2** 在 E2b 上加（健康 KD 的 batch 不做课程）。

## 数据与评估

主测试集是未见过的 PVQD 说话人加 CHiME 噪声；另外两个健康集衡量 Student 在 PVQD 之外保住了多少。

| 数据 | 说话人 | 音频对 | 用途 |
| --- | --: | --: | --- |
| PVQD–CHiME train | 206 | 1,230 | 所有方法的监督训练 |
| PVQD–CHiME validation | 45 | 269 | 选 checkpoint 和 raw/EMA 权重 |
| PVQD–CHiME test | 45（健康 16，病理 29） | 264（96 / 168） | 最终评估，只读一次 |
| VoiceBank–DEMAND train（去掉 dev） | 26 | 10,802 | E2b 和 C2 的健康 KD 输入 |
| VoiceBank–DEMAND dev | 2（p226、p287） | 770 | 选 β |
| VoiceBank–DEMAND test | 2（p232、p257） | 824 | 健康外域评估 |
| LibriSpeech test-clean + WHAM! tt | 40 | 796 | 未见过的健康集评估（探索性） |

PVQD–CHiME 把 1,763 条 PVQD 语音各加一次 CHiME 噪声，SNR 取自 U\[−6, 14\] dB。划分按说话人进行（seed 433），按诊断组和性别分层；“健康”指诊断为 N 或 BL。所有音频为 16 kHz。新健康集用 LibriSpeech test-clean（每人最多 20 句，2–15 秒）与 WHAM! 测试噪声按相同 SNR 范围混合。

**指标。** SI-SDR（主指标）、eSTOI、PESQ（PESQC2）和 fwSSNR，逐条对 clean 参考评分，再按子集取平均。

**Checkpoint 选择。** 每个 epoch 结束后，在全部 269 条 val 上分别评估 raw 和 EMA 权重，取病理组 SI-SDR 最高者，并要求健康组 SI-SDR 相对 Teacher 下降不超过 0.5 dB。所有配置在读取 PVQD test 前锁定；组合实验、新健康集和渐进式训练都是之后才加的，属于探索性结果。

**统计。** 表中为 3 个 seed 的均值 ± 标准差。PVQD test 上方法间的差异附有按说话人的配对 bootstrap 95% 置信区间（1,000 次重采样，每条语音先对 seed 取平均）。

## 结果

FT 在 PVQD 上最好，E2b 是唯一同时保住 VoiceBank 的方法，在新健康集上各方法没有明显差别。

### PVQD–CHiME test

| 方法 | 病理 SI-SDR (dB) | 病理 eSTOI | 病理 PESQ | 病理 fwSSNR (dB) | 健康 SI-SDR (dB) | 病理 Δ FT (dB) \[95% CI\] |
| --- | --: | --: | --: | --: | --: | --: |
| Noisy | 3.92 | 0.522 | 1.65 | 6.45 | 4.26 |  |
| E0 Teacher | 9.12 | 0.672 | 2.18 | 8.62 | 12.74 | −3.61 \[−4.61, −2.72\] |
| E1 FT | **12.73 ± 0.02** | **0.724** | 2.56 | 10.12 | **14.83** | 0 |
| KD α = 0.10 | 12.67 ± 0.04 | **0.724** | 2.57 | 10.16 | 14.78 | −0.06 \[−0.10, −0.03\] |
| E1b L2-SP | 12.61 ± 0.02 | 0.720 | 2.58 | 10.26 | 14.70 | −0.13 \[−0.16, −0.10\] |
| E2b 健康 KD β = 1 | 12.54 ± 0.05 | 0.722 | 2.56 | 10.11 | 14.74 | −0.19 \[−0.31, −0.09\] |
| E2 KD α = 0.25 | 12.36 ± 0.03 | 0.723 | 2.59 | 10.10 | 14.61 | −0.37 \[−0.51, −0.25\] |
| KD α = 0.50 | 11.10 ± 0.08 | 0.708 | 2.48 | 9.50 | 13.96 | −1.63 \[−2.22, −1.10\] |
| α = 0.10 + β = 1（探索性） | 12.45 ± 0.07 | 0.722 | 2.56 | 10.04 | 14.70 | −0.28 \[−0.45, −0.15\] |

病理组 SI-SDR 上，所有方法相对 FT 的置信区间都不含 0。PESQ 和 fwSSNR 的跨 seed 波动更大（fwSSNR 标准差最高 0.43 dB），区分不出方法；E2 的 PESQ 略高（2.59），也在波动范围内。PVQD 健康说话人在所有方法下都比 Teacher 提升约 2 dB，所以在 PVQD 内部看不到遗忘。按诊断类别看，atrophy 和 paralysis/paresis 相对 Teacher 提升最大（约 +5 dB），在每个测试条数多于 1 条的诊断类别里，FT 都是最好的方法。

E2b 在病理组比 E2 高 +0.18 dB \[+0.05, +0.30\]。组合实验比 E2b 低 0.09 dB \[0.05, 0.15\]，说明在健康 KD 之上再加 PVQD KD 只会损失 PVQD 表现。

### PVQD 之外的健康语音

| 方法 | VoiceBank–DEMAND SI-SDR 相对 Teacher (dB) | LibriSpeech + WHAM! SI-SDR 相对 Teacher (dB) |
| --- | --: | --: |
| E0 Teacher | 0（14.17） | 0（12.49） |
| E1 FT | −3.22 ± 0.16 | +1.12 ± 0.03 |
| KD α = 0.10 | −2.93 ± 0.18 | +1.18 ± 0.04 |
| E1b L2-SP | −2.94 ± 0.19 | +1.17 ± 0.05 |
| E2 KD α = 0.25 | −2.43 ± 0.06 | +1.20 ± 0.02 |
| KD α = 0.50 | −1.36 ± 0.05 | +0.87 ± 0.01 |
| E2b 健康 KD β = 1 | **−0.11 ± 0.13** | +1.13 ± 0.03 |
| α = 0.10 + β = 1（探索性） | −0.11 ± 0.13 | +1.11 ± 0.03 |

在 VoiceBank 上，α 越大 SI-SDR 损失越小，同时 PVQD 表现越差（见下图）。这一损失主要体现在 SI-SDR 上：FT 的 PESQ 与 Teacher 持平（3.29 对 3.27），eSTOI 只降 0.012。E2b 几乎完全消除了这一下降，但它训练时用过 VoiceBank 的噪声和录音条件，所以对 E2b 而言 VoiceBank test 只衡量未见说话人。

![PVQD 病理组与 VoiceBank 保持的权衡](figures/kd_tradeoff_zh.png)

*PVQD–CHiME test 与 VoiceBank–DEMAND test，每个方法 3 个 seed（test\_summary.md、all\_methods\_summary.md）*

在 LibriSpeech + WHAM! 上，所有 Student 都比 Teacher 高约 1.1 dB，方法之间相差不到 0.1 dB（α = 0.50 除外），E2b 在这里没有优势。

### 渐进式训练（锁定后扩展）

按由易到难的顺序喂训练数据，既没有改善病理语音，也没有减少遗忘；两组都没达到跑之前定好的判定标准。

| SI-SDR (dB)，3 seed | E1 FT | C1 课程 FT | E2b β = 1 | C2 课程 + β = 1 |
| --- | --: | --: | --: | --: |
| PVQD 病理组 | 12.73 ± 0.02 | 12.75 ± 0.01 | 12.54 ± 0.05 | 12.54 ± 0.02 |
| PVQD 健康组 | 14.83 ± 0.02 | 14.87 ± 0.01 | 14.74 ± 0.01 | 14.80 ± 0.01 |
| VoiceBank 相对 Teacher | −3.22 ± 0.16 | −3.40 ± 0.02 | −0.11 ± 0.13 | −0.02 ± 0.05 |
| LibriSpeech + WHAM! 相对 Teacher | +1.12 ± 0.03 | +1.06 ± 0.02 | +1.13 ± 0.03 | +1.06 ± 0.02 |

- **C1 对 E1：** 病理组 +0.02 dB \[−0.01, +0.04\]，置信区间含 0；VoiceBank 反而差 0.18 dB，没有达到“好 0.5 dB 以上”。
- **C2 对 E2b：** 病理组 −0.01 dB \[−0.04, +0.02\]，置信区间含 0。VoiceBank 略好（−0.02 对 −0.11 dB），但与 FT 的差距仍是 −0.20 dB \[−0.32, −0.10\]。
- **次要现象：** 健康组 SI-SDR 有很小但显著的提升（C1 +0.03 dB，C2 +0.06 dB），C1 病理组 eSTOI +0.002，跨 seed 波动更小；新健康集上两组都比不用课程低约 0.06 dB。

## 讨论与局限

KD 只在 Teacher 判断准确的数据上有用。在 PVQD 输入上，Teacher 的输出比 clean 目标差，把 Student 往 Teacher 拉的作用和一般正则一样：用病理组收益换外域保持。在 VoiceBank 保持程度相同时（两者都比 FT 高约 0.29 dB），KD α = 0.10 在 PVQD 上的代价比 L2-SP 小（−0.06 对 −0.13 dB），说明 KD 是比“拉回初始权重”更有针对性的正则，不过 λ 只试了一档。把 KD 放到健康输入上（E2b）就把两个目标分开了：监督损失负责 PVQD 适配，Teacher 只在它可靠的数据上约束 Student。

新健康集的结果限定了这里“遗忘”的含义。FT 在 VoiceBank–DEMAND 上掉 3.2 dB，却在 LibriSpeech + WHAM! 上高 1.1 dB，说明损失和 DEMAND 的噪声与录音条件有关，而不是对健康语音的整体遗忘。可能的原因有两个。其一，WHAM! 的城市噪声（餐厅、咖啡馆、酒吧）与 PVQD–CHiME 用的 CHiME 噪声相近。其二，新集按与 PVQD–CHiME 相同的 SNR 范围 U\[−6, 14\] dB 混合，Student 对这一 SNR 分布的适配可能直接迁移过来。Teacher 本身也是在 CHiME 噪声上训练的，所以单靠噪声类型解释不了 Student 为什么比它高；按 SNR 分段看结果可以区分这两种解释。

渐进式训练没有效果，可能有两个原因。第一，6 个 run 选中的都是最后一个 epoch（EMA 权重），也就是用全量数据训练的那个；在只有 5 个 epoch 的微调里，最后两个全量 epoch 基本冲掉了前面“先易后难”的顺序。第二，用 Teacher 定义的难度主要由 SNR 决定（最低 SNR 档 5.2 dB，最高档 16.1 dB），病理程度的影响小得多（病理组 9.8 dB，健康组 12.7 dB），所以这个课程更接近“先高 SNR”，而不是“先轻度病理”。用临床严重程度评分来定义难度，或者让简单样本池保持更久，才能更直接地检验这个思路。

**局限。**

- PVQD train 与 test 很可能共用同一批 CHiME 噪声录音，且所有说话人朗读同样的 6 句话。PVQD 上的结果衡量的是对新说话人的泛化，不是对新噪声或新文本的泛化。
- PVQD test 只有 45 位说话人（病理 29 位），VoiceBank test 只有 2 位。VoiceBank test 第一次读取属于探索性诊断，并据此推进了 E2b；β 之后在独立的 VoiceBank dev 上选择。
- E2b 训练时见过 VoiceBank 音频，因此它在 VoiceBank 上的结果与 E1、E2 的“完全未见域”不是同一含义。
- Teacher 的来源域 WSJ0–CHiME3 受 LDC 授权限制无法取得，“保持 Teacher 能力”只能间接衡量。
- VoiceBank 上的下降主要体现在 SI-SDR，PESQ 和 eSTOI 几乎不变；感知上的退化可能比 SI-SDR 数字显示的小。
- 新健康集只有跨 seed 的标准差，没有按说话人的置信区间。组合实验、新健康集和渐进式训练都是读过 PVQD test 之后加的，属于探索性结果。

## 结论

研究问题的回答是：**不能**。在病理语音上做 KD，效果不如普通微调。但把 KD 用在健康语音上，能以很小的代价防止模型在其他噪声域上退化。

1. **FT 最适合提升病理语音。** 病理组 SI-SDR 从 9.12 提到 12.73 dB（+3.6 dB）。所有 KD 和正则方法都比它低，且差异显著。PVQD 上健康与病理之间的差距从 3.62 dB（Teacher）缩小到 2.10 dB。
2. **PVQD 上的 KD 只是一种取舍。** α 越大，VoiceBank 上保住的越多（−3.22 → −1.36 dB），PVQD 上的收益也越少（−0.06 → −1.63 dB），并没有同时改善两边。
3. **健康语音 KD（E2b）是推荐方案。** 病理组只比 FT 低 0.19 dB，VoiceBank 基本不掉（−0.11 dB，FT 是 −3.22 dB）。再加上 PVQD 上的 KD 没有额外好处。
4. **FT 的“遗忘”有明确范围。** 它出现在噪声与训练数据差别大的 VoiceBank–DEMAND 上；在噪声接近 CHiME 的新健康语料上，所有微调模型反而比 Teacher 高约 1.1 dB。
5. **由易到难的渐进式训练没有帮助。** 按 Teacher 难度排序训练数据后，FT 和 E2b 的病理组 SI-SDR 变化都不到 0.02 dB，置信区间含 0。
