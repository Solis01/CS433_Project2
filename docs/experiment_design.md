# P2 实验设计 · 病理语音增强的 Knowledge Distillation

2026-12-09 · 第一轮实验方案（v2，按评审意见修订；v1 备份见 [experiment_design_v1_2026-12-09.md](experiment_design_v1_2026-12-09.md)）

## 1. 研究问题

在同一预训练 CR 模型上，用冻结 Teacher 的预测约束 Student，能否比普通 Fine-tuning 更好地改善病理语音增强，同时保住对健康语音的表现？

第一轮用 StoRM 的 NCSN++M predictive denoiser（`denoiser-only`），沿用学姐项目说明中的 StoRM 路线。Teacher 和 Student 使用同一架构。重点检验 KD 作为域适配的约束是否有用。 [项目说明](../Project_%20Knowledge%20Distillation%20_%20Mixture%20of%20Expert%20for%20Speech%20Enhancement.md)

需要注意：Teacher 和 Student 同架构、看同一段 PVQD 输入，而 Teacher 在病理语音上本身比 clean 标签差。因此 PVQD 上的 KD 本质是“把 Student 往 Teacher 拉”的正则。若 E2 优于 E1，需要排除“只是少适配了一点”的解释（见 E1b），并检验“KD 放在健康数据上”这一更贴合目标的做法（见 E2b）。

## 2. 实验组

| 组别 | 训练数据 | 训练目标 | 用途 | 优先级 |
| --- | --- | --- | --- | --- |
| — | — | — | Noisy Input 参考 | — |
| E0 | — | Pretrained CR Teacher | 预训练模型表现 | P0 |
| E1 | PVQD train | 监督损失（$\alpha=0$） | 只用 PVQD 标签适配 | P0 |
| E2 | PVQD train | 监督 + PVQD 上的 KD，$\alpha=0.25$ | 同等预算下 KD 的作用 | P0 |
| E2b | PVQD train + VoiceBank–DEMAND train 的 noisy 输入（扣除 VB dev 说话人） | PVQD 监督 + 健康语音 KD | 检验健康语音上的 KD 能否在保住 PVQD 收益的同时减轻外域退化 | P1（VB 诊断已支持） |
| E1b | PVQD train | 监督 + L2-SP 参数正则 | 排除“KD 只是普通正则”的解释 | P1 |
| E3/E4 | PVQD train | $\alpha=0.10,\ 0.50$ | KD 权重消融 | P2 |

所有组共用一个训练入口、Student 初始化、数据顺序与裁剪策略、optimizer、学习率、batch size、训练步数、EMA 设置和 checkpoint 选择规则，只改变损失项。核心比较是 **E2 − E1**；**E2b − E1** 看健康数据 KD；**E2 − E1b** 看 KD 是否优于同类正则。**E1 − E0**、**E2 − E0** 衡量相对预训练模型的总体变化。

## 3. 模型初始化与 loss

设 $Y$ 和 $X$ 分别为同一个音频片段的 noisy 与 clean 变换后频谱，$f_S$、$f_T$ 为 Student 与 Teacher。沿用本地 StoRM 的 MSE reduction（每样本平方误差求和乘 $1/2$，再对 batch 平均）。 [StoRM 监督损失](../storm/sgmse/model.py#L329)

$$
\ell(A,B)=\frac{1}{2N}\sum_{i=1}^{N}\sum_j |A_{ij}-B_{ij}|^2
$$

$$
\mathcal L_{\mathrm{sup}}=\ell(f_S(Y_p),X_p),\qquad
\mathcal L_{\mathrm{KD}}=\ell(f_S(Y_p),f_T(Y_p)),\qquad
\mathcal L=(1-\alpha)\mathcal L_{\mathrm{sup}}+\alpha\mathcal L_{\mathrm{KD}}
$$

- **E2b**：每步另取一个健康 noisy batch $Y_h$，$\mathcal L=\mathcal L_{\mathrm{sup}}(Y_p)+\beta\,\ell(f_S(Y_h),f_T(Y_h))$，初值 $\beta=1$。健康输入使用项目指定的健康配对数据 VoiceBank–DEMAND 官方 **train**（28 人版）noisy，先按说话人固定划出 VB dev，E2b 只用其余 train noisy。VB test（p232、p257）与 train 说话人不重叠，衡量未见说话人的表现；汇报时注明 E2b 已接触 VB 数据域。WSJ0–CHiME（Teacher 训练数据）因 LDC 授权无法取得，不作为前提（2026-12-10 决定，见 6.4）。
- **E1b**：$\mathcal L=\mathcal L_{\mathrm{sup}}+\lambda\lVert\theta_S-\theta_0\rVert^2$，$\theta_0$ 为初始权重。$\lambda$ 先粗扫一档，使正则项在初期与 $\alpha\mathcal L_{\mathrm{KD}}$ 同量级。
- 在 Kuma 验证预训练 checkpoint 可加载，记录 SHA-256，并与 GNoto 的 `restored.ckpt` 核对是否同一份权重。
- 若 checkpoint 带 EMA，使用 EMA 权重初始化 Student，并为每组新建 optimizer 和 Student EMA。 [StoRM EMA 加载与切换](../storm/sgmse/model.py#L86)

### 3.1 实现要点（必须）

- **Teacher 不注册为 Student LightningModule 的子模块**（不要写 `self.teacher = model`）。否则 Teacher 参数会进入 `self.parameters()`，也就进入 optimizer 和 Student EMA；而且 Lightning 调 `train()` 时会递归调用 Teacher 重写过的 `train()`，把 EMA 权重换回原始权重。做法：加载 Teacher 后把 EMA 权重 copy 进参数，`eval()` + `requires_grad_(False)`，用普通 list/dict 持有，前向放在 `torch.no_grad()` 里。
- **EMA**：默认 `ema_decay=0.999`，本轮约 1.5k 步（1,230/4 × 5 epochs）后 EMA 中仍约有 $e^{-1.5}\approx 22\%$ 的初始权重，会把 E1 也拉向 Teacher、压小 E2−E1。本轮统一用 `ema_decay=0.99`，并同时评估 raw 与 EMA 权重。
- 短测检查：Teacher 梯度为空、权重哈希不变；Student 已更新；optimizer 参数组只含 Student。
- 日志分别记录监督、KD/正则和总 loss。跨组曲线优先比较共同的监督 loss。

## 4. 数据和评估

| 数据 | 说话人 | 音频条数 | 用途 |
| --- | ---: | ---: | --- |
| PVQD–CHiME train | 206 | 1,230 | 所有训练组的共同监督数据 |
| PVQD–CHiME validation | 45 | 269 | 选 checkpoint、$\alpha/\beta/\lambda$ |
| PVQD–CHiME test | 45 | 264 | 配置锁定后只评一次 |
| VoiceBank–DEMAND train（28 人） | 28，按说话人固定划出 dev | 11,572 | E2b 蒸馏输入；VB dev 用于外域选模或调 $\beta$ |
| WSJ0–CHiME | Teacher 的训练数据 | 无 LDC 授权，不使用 | 仅可选：若课程/实验室有授权，补测来源域保持 |
| VoiceBank–DEMAND test | 官方划分（p232、p257） | 824 | 健康语音评估；已做探索性诊断，见 6.2 |

沿用 seed 433 的 speaker-level split。按 CSV 对同名 clean/noisy WAV 建 `tr/cv/tt` 软链接，复用 StoRM DataLoader。训练前确认文件数为 1,230/269/264、clean/noisy 一一对应、说话人无交集。VB-DEMAND 原始为 48 kHz，统一重采样到 16 kHz。 [划分说明](../data/splits/pvqd_chime/README.md) · [StoRM DataLoader](../storm/sgmse/data_module.py#L39)

- **统一指标**：PESQC2、eSTOI、SI-SDR、fwSSNR（`pesqc2`、`pysepm.fwSNRseg`）。所有组对着相同 clean reference 逐条评分，再按子集取均值。 [PESQC2](https://pypi.org/project/pesqc2/) · [fwSSNR 实现](https://github.com/schmiph2/pysepm/blob/master/pysepm/qualityMeasures.py)
- **Checkpoint 选择**：每个 epoch 结束后用离线脚本在**全部 269 条** val 上评分（StoRM 训练内验证默认只评前 10 条，`num_eval_files=10`，不用于选模型）。主指标为 val 病理组平均 SI-SDR，并要求 val Healthy SI-SDR 相对 E0 下降不超过 0.5 dB；若无满足条件的 checkpoint，按实际分数报告取舍。
- **健康与来源域表现的测量**：PVQD Healthy 衡量目标域的健康说话人表现。用 VoiceBank–DEMAND 衡量另一种说话人与噪声条件下的健康语音泛化（项目指定的健康数据）。Teacher 来源域（WSJ0–CHiME）因授权不测。E1 在 PVQD Healthy 上相对 E0 提升约 2.12 dB。 [P0 验证结果](../results/kuma/p0-20261209.kSc3D5/validation_summary.md) · [StoRM 数据生成与 checkpoint](https://github.com/sp-uhh/storm)
- **外域门槛的使用**：若要用外域表现筛选 checkpoint 或调蒸馏权重，在独立 VB dev 上预先定义相对 E0 的容忍线。官方 test 用于配置锁定后的评估。若先对锁定的 E0/E1/E2 跑官方 test 并据此调整实验方向，应将该次读取标为探索性诊断。
- **随机性与显著性**：P0 组（E1、E2）各跑 3 个 seed（433/434/435），报告均值 ± std。E2−E1 在 test 上做按说话人重采样的 paired bootstrap（1,000 次）给出 95% CI。P1 组先跑 1 个 seed，有效再补。
- **最终表**：PVQD 全部 / Healthy / Pathological，以及 VB-DEMAND；诊断细分作补充，标注每组说话人数和音频数。
- 已有 GNoto PVQD test 历史结果（PESQ-WB、eSTOI、SI-SDR）；在 Kuma 重跑 E0 时须复现 eSTOI 0.713、SI-SDR 10.44 dB，确认评估流程一致后再补 PESQC2 和 fwSSNR。 [历史 Baseline](gnoto_baseline_2026-12-09.md)

### 4.1 E2b 前的诊断

先锁定已有 E0、E1、E2 的 checkpoint 和 raw/EMA 选择，对同一份外域数据比较 SI-SDR 与 eSTOI。记录 E1 − E0、E2 − E0 和 E2 − E1，并在配对样本上比较。可先用 seed 433 验证流程，再用已经训练好的另外两个 seed 复核，无需重训。

若 E1 在 VB 明显下降，推进 E2b，检验它能否在保持 PVQD 病理收益的同时缓解外域退化，研究问题表述为跨域泛化。若无实质下降，报告重点转到 FT 的适配收益和当前 KD 的结果。（原计划另测 WSJ0–CHiME 来源域，因授权取消。）

### 4.2 已知局限（报告中注明）

- PVQD train/test 很可能共用同一批 CHiME 噪声录音，且所有说话人朗读相同的 6 句话。本实验衡量的是**说话人泛化**，不是噪声或文本泛化。
- 测试集仅 45 名说话人，单 seed 的小差异不足以下结论。

## 5. 执行顺序与组会交付

1. **数据与权重上 Kuma。** 把 checkpoint、PVQD 音频同步到 scratch，记录 SHA-256，与 `restored.ckpt` 核对。建 `tr/cv/tt` 软链接并做文件数和说话人检查。
2. **E0 复现。** 在 Kuma 跑 PVQD val + test 的 4 指标评估，复现 GNoto 的 eSTOI/SI-SDR，锁定评估脚本。
3. **共享训练入口 + 短测。** 按 3.1 实现 Teacher 隔离和 EMA 设置。E1、E2 各跑约 10 个 batch，检查参数更新、Teacher 冻结和 checkpoint 保存。
4. **第一轮训练（P0）。** Adam、lr $10^{-5}$、batch size 4、5 epochs、`ema_decay=0.99`，先跑 seed 433 的 E1/E2，再补 seed 434/435。显存不足时所有组用相同调整。记录环境、代码版本、权重与 split、超参数、Slurm job ID、步数和 checkpoint。
5. **先做外域诊断。** 用锁定的 E0/E1/E2 测同一份外域数据，再决定是否推进 E2b。VB test 已取得并完成诊断，结果支持推进 E2b。
6. **P1/P2。** E2b 使用 VB train noisy；E1b 和 $\alpha=0.10$ 按原优先级各先跑 1 个 seed。配置锁定后再做正式 test。
7. **12 月 11 日组会。** 展示研究问题、Kuma 复现的 Teacher Baseline、E1/E2 训练状态和已有 val 分数。未完成的对比标为待完成。

## 6. 进展与待办（2026-12-10 更新）

### 6.1 已完成

| 项目 | 状态 | 记录 |
| --- | --- | --- |
| 数据与权重上 Kuma、split 检查 | 完成 | P0 批次 `p0-20261209.kSc3D5` |
| E0 复现 | 完成。PVQD test eSTOI 0.713、SI-SDR 10.437 dB，与 GNoto 一致 | [P0 对照表](../results/kuma/p0-20261209.kSc3D5/validation_summary.md) |
| E1 FT / E2 KD（α=0.25）× 3 seed，PVQD val 选模 | 完成 | 同上 |
| VoiceBank–DEMAND 外域诊断 × 3 seed（E0/E1/E2） | 完成，探索性 | [VB 复核](../results/kuma/vb-diagnostic-20261209.6YZFlt/replication_summary.md) |
| E1b L2-SP（λ=2.685）、KD α=0.10 × 3 seed，PVQD val 选模 | 完成（作业 5262072–75、5266111–18） | [P1 对照表](../results/kuma/p1-20261210.UmLGdU/validation_summary.md) |
| VoiceBank–DEMAND train（28 人）下载到 Kuma | 完成，MD5 已核对 | `vb-train-20261210/archives` |
| E1b、KD α=0.10 × 3 seed 的 VB test 补测 | 完成（作业 5266700–05） | [VB 全方法对照](../results/kuma/vb-diagnostic-20261209.6YZFlt/all_methods_summary.md) |
| E4 KD α=0.50 × 3 seed（PVQD val + VB test） | 完成（作业 5266776–84） | 同上两表 |
| VB train 划分（tr 10,802 对 / 26 人，dev 770 对 / p226、p287，16 kHz） | 完成（作业 5266791） | `vb-train-20261210/dataset` |
| E2b 训练入口 + 短测；seed 433 β = 1 / 10 / 50（PVQD val + VB dev + VB test） | 完成（作业 5266795–5266865） | 同上两表；VB dev 见 6.2 |
| E2b β=1 × 3 seed | 完成（作业 5267331–39） | 同上 |

### 6.2 目前结论（PVQD val + VB test，均未动 PVQD test）

- **PVQD 目标域：FT 最好。** 病理组 SI-SDR：E1 13.294 ± 0.022，E2（α=0.25）12.896 ± 0.037，E2 − E1 = −0.398 ± 0.035 dB（3 seed）。KD α=0.10 为 13.240 ± 0.031（配对差 −0.054 ± 0.012），E1b L2-SP 为 13.147 ± 0.027（配对差 −0.147 ± 0.005），均为 3 seed。顺序 FT > α=0.10 > L2-SP > α=0.25，差距稳定但都小于 0.4 dB。所有组 Healthy 相对 E0 均提升约 +1.9～+2.1 dB，PVQD 内部看不到遗忘。
- **VB 外域：FT 退化明显，KD 缓解一部分。** SI-SDR 相对 E0（14.168）：E1 −3.22 dB，E2 −2.43 dB，KD − FT = +0.788 ± 0.217 dB（3 seed）。PESQC2 基本持平，eSTOI 降约 0.01。
- **VB 上的 E1b 与 α=0.10（3 seed）：** 相对 E1 的 VB SI-SDR 配对差：L2-SP +0.283 ± 0.289，α=0.10 +0.292 ± 0.088 dB。两者外域保持相当，但 α=0.10 在 PVQD 病理组上比 L2-SP 高约 0.09 dB，即在两个维度上都不差于 L2-SP。

| 方法 | PVQD 病理 Δ E1 | VB SI-SDR Δ E1 |
| --- | ---: | ---: |
| KD α=0.10 | −0.054 ± 0.012 | +0.292 ± 0.088 |
| E1b L2-SP | −0.147 ± 0.005 | +0.283 ± 0.289 |
| E2 KD α=0.25 | −0.398 ± 0.035 | +0.788 ± 0.217 |

- **α 曲线（3 seed）：** α=0.50 的 PVQD 病理组 SI-SDR 为 11.380 ± 0.025（Δ E1 −1.914 ± 0.046），VB 相对 E0 −1.361 ± 0.054（Δ E1 +1.859 ± 0.179）。α 越大外域保持越多、PVQD 收益越少，近似单调。
- **E2b（seed 433，β 粗扫）：** 健康语音 KD 几乎同时保住两边。

| β | PVQD 病理 SI-SDR（Δ E1 同 seed） | VB dev SI-SDR（E0 12.503，E1 11.017） | VB test Δ E0 |
| ---: | ---: | ---: | ---: |
| 1 | 13.208（−0.106） | **12.657** | −0.178 |
| 10 | 12.747（−0.567） | 12.590 | +0.093 |
| 50 | 11.833（−1.481） | 12.561 | −0.005 |

  **β=1 三个 seed：** PVQD 病理组 13.189 ± 0.020（Δ E1 −0.105 ± 0.002），VB dev 12.708 ± 0.053（E0 12.503），VB test 相对 E0 −0.112 ± 0.130（Δ E1 +3.108 ± 0.100）。

  按预设规则（PVQD val 门槛 + VB dev）选 **β=1**：PVQD 只比 E1 低约 0.1 dB，VB dev 甚至略高于 E0，而 E1 在 VB test 平均掉 3.22 dB（seed 433 为 3.39 dB）。β 是在 VB dev 上选的，VB test 未参与选择。注意 E2b 训练用过 VB train 的噪声与录音条件，VB test 只衡量未见说话人，应与 E1/E2 的“完全未见域”区分开汇报。
- **初步解读：** KD 呈现目标域收益与外域保持之间的权衡，α 越大外域保持越多、PVQD 收益越少。在同等外域保持下，KD α=0.10 的 PVQD 代价比 L2-SP 小，说明 KD 不只是普通的参数正则（仅比较了一档 λ，且 VB 只有 2 位说话人，结论偏初步）。按 4.1，VB 上 FT 明显下降，研究问题按“跨域泛化”表述，并据此推进 E2b。

### 6.2b PVQD test 最终结果（配置锁定后只读一次）

完整表格、配对 bootstrap CI 与诊断类别细分见 [test 汇总](../results/kuma/test-20261210/test_summary.md)（作业 5267578–95）。E0 在 test 上 SI-SDR 10.437、eSTOI 0.713，与 GNoto 一致。

| 方法（3 seed） | 病理 SI-SDR | 病理 Δ E1 [95% CI] | VB test Δ E0（见 6.2） |
| --- | ---: | ---: | ---: |
| E0 Teacher | 9.120 | — | 0 |
| E1 FT | 12.733 ± 0.020 | — | −3.22 |
| KD α=0.10 | 12.671 ± 0.035 | −0.062 [−0.096, −0.032] | −2.93 |
| E1b L2-SP | 12.607 ± 0.019 | −0.126 [−0.156, −0.097] | −2.94 |
| E2b 健康 KD β=1 | 12.544 ± 0.047 | −0.189 [−0.312, −0.088] | **−0.11** |
| E2 KD α=0.25 | 12.364 ± 0.029 | −0.369 [−0.505, −0.253] | −2.43 |
| KD α=0.50 | 11.100 ± 0.076 | −1.633 [−2.224, −1.101] | −1.36 |

- Test 上的排序与 val 一致：FT 在 PVQD 病理组最高，所有正则化/KD 方法都付出小而显著的代价（CI 不含 0）。
- **E2b 是最好的权衡**：PVQD 病理组只比 FT 低 0.19 dB，比 E2 高 0.18 dB [+0.04, +0.30]，同时 VB 基本不掉（FT −3.2 dB）。相对 E0，E2b 在病理组提升 +3.42 dB [+2.59, +4.39]，健康组 +2.00 dB。
- 按诊断类别，所有方法在 atrophy、paralysis_paresis 上相对 E0 提升最大（约 +5 dB），排序与总体一致；other_disorder 只有 1 条，不作结论。
- 研究问题的回答：在 PVQD 上用 Teacher 预测做 KD，不能比普通 FT 更好地改善病理语音；但把 KD 放到健康语音上（E2b），能以约 0.2 dB 的病理组代价保住 Teacher 对健康外域语音的能力。

### 6.2c 锁定后的扩展（2026-12-11，探索性，不参与 6.2b 排名）

**扩展 1：PVQD KD + 健康 KD 同时开（α=0.10 + β=1）。** 这组是在读过 PVQD test 之后才加的，只作探索。代码在 `combo-20261210/code`，只开 α 或只开 β 时与原实现等价；作业 5267674–89，全部完成。

| 指标（3 seed） | E1 FT | E2b β=1 | α0.10+β=1 | 组合 − E2b |
| --- | ---: | ---: | ---: | ---: |
| PVQD val 病理 SI-SDR | 13.294 ± 0.022 | 13.189 ± 0.020 | 13.095 ± 0.047 | −0.094 |
| VB dev SI-SDR | — | 12.708 | 12.707 | ≈0 |
| VB test Δ E0 | −3.22 | −0.112 ± 0.130 | −0.112 ± 0.126 | ≈0 |
| PVQD test 病理 SI-SDR | 12.733 ± 0.020 | 12.544 ± 0.047 | 12.451 ± 0.067 | −0.093 [−0.150, −0.048] |
| PVQD test 健康 SI-SDR | 14.831 ± 0.020 | 14.740 ± 0.011 | 14.703 ± 0.004 | −0.037 [−0.106, +0.030] |

- 结论：**没有收益**。健康外域的保持完全来自 β 项（VB 与 E2b 相同）；再加 α=0.10 只让 PVQD 病理组多掉约 0.09 dB（CI 不含 0）。报告里可作为一句话的负结果：两种 KD 不互补，E2b 单独用即可。

**扩展 2：真正未见过的健康集（LibriSpeech test-clean + WHAM! tt）。** E2b 训练时见过 VB train 的录音和噪声条件，VB test 只能说明换说话人后仍有效。新集 40 位说话人，每人最多 20 句（2–15 秒），共 796 对，SNR U[−6, 14] dB（与 PVQD–CHiME 生成范围一致），语音和噪声都不在任何模型的训练数据里；脚本 `scripts/data/prepare_heldout_libri_wham.py`。E0 与 6 个锁定方法 × 3 seed 直接评估，不重新训练，另附组合组（作业 5270668–88；首批中分到 kh065 的作业因该节点 GPU ECC 故障失败，已排除该节点重跑）。完整表见 [held-out 汇总](../results/kuma/heldout-20261210/heldout_summary.md)。

| 方法（3 seed） | SI-SDR Δ E0 | 配对 Δ E1 | 对照：VB test Δ E0 |
| --- | ---: | ---: | ---: |
| E0 Teacher（12.494 dB） | 0 | — | 0 |
| E1 FT | +1.115 ± 0.026 | — | −3.22 |
| E2 KD α=0.25 | +1.204 ± 0.019 | +0.089 ± 0.033 | −2.43 |
| KD α=0.10 | +1.177 ± 0.041 | +0.062 ± 0.044 | −2.93 |
| E1b L2-SP | +1.169 ± 0.045 | +0.053 ± 0.062 | −2.94 |
| E2b β=1 | +1.125 ± 0.032 | +0.009 ± 0.036 | −0.11 |
| α0.10+β=1（探索） | +1.107 ± 0.034 | −0.009 ± 0.042 | −0.11 |
| KD α=0.50 | +0.871 ± 0.005 | −0.245 ± 0.031 | −1.36 |

- **所有 Student 在这个集上都比 Teacher 好约 +1.1 dB**，没有遗忘；方法间差距 ≤0.1 dB（α=0.50 除外），E2b 在这里没有优势。
- 解释：WHAM! 噪声（餐厅、咖啡馆、酒吧等城市环境）与 CHiME3 / PVQD–CHiME 的噪声类型接近，所以这个集只换了说话人和语料，噪声域其实是 Student 训练过的。FT 在 VB 上的 −3.2 dB 主要是对 **DEMAND 类噪声/录音条件** 的遗忘，而不是对“健康语音”整体的遗忘；E2b 的作用是保住这类不同噪声域。
- 报告措辞：E2b 的外域保持结论限定为 VB–DEMAND 噪声域；在接近训练噪声的新语料上，所有微调方法都能泛化，KD 无额外收益。



### 6.2d 渐进式训练扩展（2026-12-11，锁定后扩展，不参与 6.2b 排名）

任务说明见 [curriculum_task_2026-12-11.md](curriculum_task_2026-12-11.md)，完整表格见 [curriculum 汇总](../results/kuma/curriculum-20261211/curriculum_summary.md)。批次 `curriculum-20261211`，作业 5275272–76（难度打分与短测）、5275322–57（正式训练与评估），全部完成。

- **设计：** 难度 = E0 Teacher 在每条 PVQD train 上的增强后 SI-SDR（越高越容易）。第 1–5 个 epoch 只用最容易的前 40% / 60% / 80% / 100% / 100%（492 / 738 / 984 / 1230 / 1230 条）。每个 epoch 先完整覆盖样本池，余下的步数在池内有放回补足，所以步数、学习率、EMA 与 E1/E2b 完全相同；第 4、5 个 epoch 等同普通训练。C1 = 课程 + 只用监督损失（对照 E1），C2 = 课程 + 健康 KD β=1（对照 E2b），健康 KD batch 不做课程。选模只用 PVQD val。
- **实现检查：** 不传 `--curriculum` 时，新旧代码前 10 个 batch 抽到的文件逐条相同，第 1 步 loss 相同，之后相对误差约 3e-5（GPU 非确定性）。`curriculum.jsonl` 中每个 epoch 的池大小、不重复样本数与设计一致，抽到样本的最低分等于池门槛。
- **难度分布：** 病理组 Teacher SI-SDR 均值 9.84 dB，比健康组（12.73 dB）低 2.9 dB，每个 SNR 档内都低 2–4 dB；但 SNR 的影响更大（最低档 5.2 dB → 最高档 16.1 dB）。所以这个课程**主要是“按 SNR 由高到低”**，病理程度是次要因素；最容易的 40% 池里病理占 53%（全集 62%）。
- **选模：** 6 个 run 全部选中 epoch-004 / EMA（即最后、用全量数据的 epoch）。

| 指标（3 seed） | E1 FT | C1 课程 FT | E2b β=1 | C2 课程+β=1 |
| --- | ---: | ---: | ---: | ---: |
| PVQD test 病理 SI-SDR | 12.733 ± 0.020 | 12.751 ± 0.010 | 12.544 ± 0.047 | 12.538 ± 0.016 |
| PVQD test 健康 SI-SDR | 14.831 ± 0.020 | 14.865 ± 0.014 | 14.740 ± 0.011 | 14.797 ± 0.005 |
| VB test Δ E0 | −3.220 ± 0.159 | −3.395 ± 0.017 | −0.112 ± 0.130 | −0.019 ± 0.048 |
| Held-out Δ E0 | +1.115 ± 0.026 | +1.057 ± 0.023 | +1.125 ± 0.032 | +1.055 ± 0.018 |

| 比较（按说话人 bootstrap） | 子集 | ΔSI-SDR [95% CI] | ΔeSTOI [95% CI] |
| --- | --- | ---: | ---: |
| C1 − E1 | 病理 | +0.018 [−0.009, +0.043] | +0.0022 [+0.0010, +0.0036] |
| C1 − E1 | 健康 | +0.034 [+0.012, +0.057] | +0.0009 [+0.0002, +0.0016] |
| C2 − E2b | 病理 | −0.006 [−0.035, +0.018] | +0.0005 [−0.0005, +0.0014] |
| C2 − E2b | 健康 | +0.058 [+0.028, +0.092] | +0.0007 [−0.0003, +0.0016] |
| C2 − E1 | 病理 | −0.195 [−0.318, −0.096] | −0.0016 [−0.0032, −0.0002] |

- **按事先写下的判定标准（任务说明第 6 节），两组都是负结果：**
  - C1：病理 SI-SDR 差的 CI 含 0（下界 −0.009）；VB test 比 E1 还差 0.18 dB，未达到“好 ≥0.5 dB”。
  - C2：病理 SI-SDR 差的 CI 含 0（下界 −0.035）；VB 条件满足（−0.02 vs −0.11），但病理条件不满足，没有缩小与 FT 的差距（C2 − E1 仍为 −0.195 dB）。
- 次要观察（不改变判定）：课程带来很小但显著的健康组 SI-SDR 提升（+0.03 / +0.06 dB）和 C1 病理 eSTOI +0.002；跨 seed 波动更小；held-out 上两组都比无课程略低约 0.06 dB。
- 解释：选模都落在用全量数据的最后一个 epoch，前 3 个 epoch 的“先易后难”在 5 个 epoch 的微调里基本被后两个全量 epoch 冲掉；而且难度主要由 SNR 决定，课程没有专门针对病理特征。报告中可作为一句负结果：在本设置下，按 Teacher 难度的课程训练不改善病理增强，也不减少 VB 遗忘。

### 6.2e 噪声增强扩展（2026-12-11，锁定后扩展，不参与 6.2b 排名）

任务说明见 [augmentation_task_2026-12-11.md](augmentation_task_2026-12-11.md)，完整表格见 [augment 汇总](../results/kuma/augment-20261211/augment_summary.md)。批次 `augment-20261211`，作业 5278020–23（短测）、5278042–77（A1/A2 训练与评估）、5278078–83（A1-long），全部完成。

- **数据（替代方案）：** 原始混合脚本（`create_data_noisetype_name.py`）和 CHiME3 背景噪声都不在 Kuma 上（`log_stats.txt` 记录的噪声路径在 Idiap 内部），经确认改用替代方案：噪声片段取原始 PVQD train 的残差 noisy − clean（只用 train；73 条削波的 mix 不进池，池 1,157 段，四类各 280–295 段；不用本条自身的噪声），混合流程照 StoRM `create_data.py` / `obtain_noise_file`（四类均匀、随机截取、SNR ~ U[−6, 14]、按语音功率缩放、不做归一化、PCM_16 写出）。1,230 条干净语音各加 3 份（seed 4331/4332/4333），共 4,920 对；同类片段都比语音短时把几段同类片段拼起来（34/3690 次）。噪声类型、SNR 分布、健康/病理比例、削波比例（5.9% vs 5.2%）都与原始 train 一致。**局限：噪声素材只有 1,157 段 0.8–5.4 s 的短片段，增强是重新组合，不是新的噪声录音，效果可能弱于原论文用完整 CHiME3 背景的设置。**
- **训练：** 总步数与 E1/E2b 相同（5 个 308 步的伪 epoch，跨伪 epoch 无放回连续抽样，共用约 1.25 遍增强数据）。A1 = FT + 增强（对照 E1），A2 = E2b β=1 + 增强（对照 E2b，健康 KD batch 不增强）。不传新参数时与原实现抽样逐条相同、第 1 步 loss 相同。7 个 run 全部选中 epoch-004 / EMA。

| 指标（3 seed） | E1 FT | A1 FT+增强 | E2b β=1 | A2 β=1+增强 |
| --- | ---: | ---: | ---: | ---: |
| PVQD test 病理 SI-SDR | 12.733 ± 0.020 | 12.743 ± 0.020 | 12.544 ± 0.047 | 12.569 ± 0.007 |
| PVQD test 健康 SI-SDR | 14.831 ± 0.020 | 14.899 ± 0.010 | 14.740 ± 0.011 | 14.822 ± 0.012 |
| 健康 − 病理差距（E0 3.62） | 2.10 ± 0.04 | 2.16 ± 0.01 | 2.20 ± 0.06 | 2.25 ± 0.01 |
| VB test Δ E0 | −3.220 ± 0.159 | −3.238 ± 0.091 | −0.112 ± 0.130 | −0.031 ± 0.004 |
| Held-out Δ E0 | +1.115 ± 0.026 | +1.102 ± 0.029 | +1.125 ± 0.032 | +1.136 ± 0.009 |

| 比较（按说话人 bootstrap） | 子集 | ΔSI-SDR [95% CI] | ΔeSTOI [95% CI] |
| --- | --- | ---: | ---: |
| A1 − E1 | 病理 | +0.010 [−0.015, +0.035] | +0.0021 [+0.0002, +0.0038] |
| A1 − E1 | 健康 | +0.067 [+0.010, +0.143] | +0.0005 [−0.0011, +0.0019] |
| A2 − E2b | 病理 | +0.024 [−0.005, +0.049] | +0.0013 [−0.0001, +0.0028] |
| A2 − E2b | 健康 | +0.082 [−0.019, +0.205] | +0.0003 [−0.0010, +0.0017] |
| A2 − E1 | 病理 | −0.164 [−0.276, −0.079] | −0.0008 [−0.0023, +0.0007] |

- **按事先写下的判定标准（任务说明第 6 节），两组都是负结果：**
  - A1：病理 SI-SDR 差的 CI 含 0（下界 −0.015），无收益。
  - A2：病理 SI-SDR 差的 CI 含 0（下界 −0.005），无收益；VB 条件满足（−0.03 vs −0.11）。
  - A2 追平 FT（加分项）：不满足，A2 − E1 仍为 −0.164 dB，CI 不含 0。
- 次要观察（不改变判定）：增强带来的提升主要在**健康组**（A1 +0.07 dB，CI 不含 0），集中在低 SNR 档（[−6, 4) dB 健康 +0.10–0.15 dB），病理组各 SNR 档只有 −0.03 到 +0.04 dB，所以病理/健康差距没有缩小，反而略扩大（2.10 → 2.16，2.20 → 2.25）。A1 病理 eSTOI +0.002（CI 刚好不含 0）。VB test、held-out 与对照组基本相同，所以**没有出现“只在 CHiME 噪声域上涨、外域变差”的情况**，但也没有外域收益。A2 跨 seed 波动明显更小。
- **探索 A1-long（seed 433，5 个真 epoch ≈ 6,150 步，不参与判定）：** 病理 SI-SDR 12.883（同 seed E1 12.756，+0.13），健康 15.074（+0.26）；但 VB test Δ E0 −3.661（E1 −3.386）、held-out +0.893（E1 +1.086）。训练更久在 PVQD 上继续涨，同时更偏向 PVQD/CHiME 域、外域遗忘更重；只有 1 个 seed，不下结论。
- **注意事项：** ① PVQD test 也是 CHiME 噪声，增强带来的任何 PVQD 收益都可能部分来自“噪声域更熟悉”，本次用的还是 train 噪声片段的重组，效应应更偏向这一点；② 原始 train/test 的噪声片段很可能截自同一批 CHiME 背景录音（4.2），增强会放大这种重叠；③ 没有用 PVQD test 调增强比例或步数。
- 解释：在步数不变时，3 倍数量的噪声组合没有改善病理增强；病理组与健康组的差距来自语音本身而不是噪声多样性，这与原论文“增强后差距仍存在”的结论一致。但因为本次噪声素材受限（替代方案），不能排除用完整 CHiME3 背景录音时效果更好。

### 6.3 配置锁定（2026-12-10 晚，PVQD test 之前）

锁定参与 PVQD test 的配置：E1 FT、E2 KD α=0.25、E1b L2-SP λ=2.685、KD α=0.10、KD α=0.50、E2b β=1，各 3 seed（433/434/435），每个 seed 用 PVQD val 选出的 checkpoint 与 raw/EMA 权重（见各批次 `selection.json`）。E2b β=10/50 只作 β 选择用，不进 test。锁定后不再按 test 结果调整任何配置；α+β 组合与 LibriSpeech+WHAM! 测试是锁定后才加的探索性扩展，见 6.2c，不参与 6.2b 排名。

### 6.4 待办（按优先级）

**本轮实验设计中的 KD 任务已全部完成（2026-12-10）。** 以下为可选扩展与收尾：

0. **写报告**：用 6.2、6.2b 和三张汇总表。
1. ~~E2b 的扩展~~：两项都已完成（2026-12-11），见 6.2c。α+β 组合无收益；LibriSpeech+WHAM! 上所有 Student 都比 E0 好约 1.1 dB，方法间无差别。
2. ~~配置锁定后跑 PVQD test~~：已完成，见 6.2b。
2b. ~~渐进式训练扩展（C1/C2）~~：已完成（2026-12-11），负结果，见 6.2d。
2c. ~~噪声增强扩展（A1/A2，另跑探索 A1-long）~~：已完成（2026-12-11），负结果（噪声素材为替代方案），见 6.2e。
3. 结果同步：每批跑完执行 `scripts/sync_kuma.sh <批次目录>`，服务器与本地 `results/kuma/` 保留同一份对照表。

### 6.5 需要的数据

| 数据 | 用途 | 现状 |
| --- | --- | --- |
| VoiceBank–DEMAND train（28 人，11,572 对） | E2b 蒸馏输入；按说话人划出独立 VB dev，用于外域选模或调 β | **已下载到 Kuma**（2026-12-10，MD5 已核对），`/scratch/kuwang/CS433-Project/vb-train-20261210/archives` |
| WSJ0–CHiME | 原计划用于来源域诊断和 E2b | **不使用**。WSJ0 是 LDC 授权语料，项目未提供；项目说明指定的健康数据是 VB–DEMAND。组会可顺带确认 EPFL 是否有 LDC 授权，有则作为可选补充 |
| VoiceBank–DEMAND test | 健康语音外域评估 | 已取得 824 对（p232、p257），已用于探索性诊断 |
| CHiME3 背景噪声（BUS/CAF/PED/STR）与学姐的混合脚本 | 噪声增强（6.2e） | **Kuma 上没有**（原路径在 Idiap 内部）；改用 PVQD train 残差噪声重组，增强数据在 `augment-20261211`（只在 scratch） |
| LibriSpeech test-clean + WHAM! noise（tt） | 未见过的健康外域测试（6.2c 扩展 2） | **已下载到 Kuma**（2026-12-10，SHA256 已记录），`heldout-20261210/archives`；公开数据（CC BY 4.0 / CC BY-NC 4.0） |

### 6.6 局限（除 4.2 外）

- VB test 只有 2 位说话人，且此次读取官方 test 属于探索性诊断；若之后用 VB 调参，需改用独立 VB dev。
- Checkpoint 选择只看 PVQD val，没有外域约束；PVQD Healthy 本身在提升，衡量不到遗忘。
- Teacher 与 Student 同架构、同输入，PVQD 上的 KD 等价于“向 Teacher 拉”的正则，E1b 是区分这一解释的关键对照。
- PESQC2 和 fwSSNR 的跨 seed 波动比 SI-SDR 大（fwSSNR 标准差可达 0.4），方法间差距多在波动内，结论以 SI-SDR / eSTOI 为主。
- 未测 Teacher 来源域（WSJ0–CHiME，无授权），“保持 Teacher 能力”只能通过 VB 这一健康外域间接衡量。LibriSpeech+WHAM! 补测（6.2c）显示遗忘集中在 DEMAND 类噪声域；WHAM! 噪声与 CHiME 相近，不能代表全新噪声域。
