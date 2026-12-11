"""Noise augmentation summary (A1 = FT + aug, A2 = E2b β=1 + aug) next to E1 and E2b.

Run from results/kuma: python3 ../../scripts/report_augment.py > augment-20261211/augment_summary.md
"""

import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from report_test import METRICS, SEEDS, SUBSETS, bootstrap, read_scores, subset_mean  # noqa: E402
from report_voicebank import load  # noqa: E402

GROUPS = [("e1", "E1 FT"), ("a1", "A1 FT + 增强"), ("e2b", "E2b β=1"), ("a2", "A2 β=1 + 增强")]
CU = Path("augment-20261211")
SNR_BINS = [(-6, -1), (-1, 4), (4, 9), (9, 14.01)]
VB = Path("vb-diagnostic-20261209.6YZFlt")
HO = Path("heldout-20261210/results")


def si_sdr(record):
    return record["groups"]["all"]["enhanced"]["si_sdr"]


def main():
    rng = np.random.default_rng(433)
    label = dict(GROUPS, e0="E0 Teacher")
    e0 = read_scores(Path("p0-20261209.kSc3D5/e0-test"))
    runs = {(k, s): read_scores(Path("test-20261210") / f"{k}-seed{s}") for k, _ in GROUPS for s in SEEDS}

    lines = ["# 噪声数据增强扩展 · 锁定后扩展，不参与 6.2b 排名", "",
             "PVQD train 每条干净语音在原有 1 份 noisy 外再混 3 份（seed 4331/4332/4333），共 4,920 对。"
             "原始 CHiME3 背景噪声和学姐的混合脚本拿不到，噪声来自原始 train 的残差 noisy − clean"
             "（只用 train；73 条削波的不进池，池 1,157 段；不用本条自身的噪声），混合流程照 StoRM create_data.py"
             "（四类均匀、随机截取、SNR ~ U[−6, 14]、按语音功率缩放、不做归一化、PCM_16 写出）。"
             "训练总步数与 E1/E2b 相同：5 个 308 步的伪 epoch，跨伪 epoch 无放回连续抽样；其余设置不变，"
             "A2 的健康 KD batch 与 E2b 相同（不增强）。选模只用 PVQD val。", "",
             "## 增强数据统计", "", (CU / "augment_stats.md").read_text().strip(), "",
             "## 实际抽样（train_list.jsonl，seed 433）", "",
             "| 方法 | 伪 epoch | 样本 | 不重复 | 其中原始 (aug0) |", "| --- | ---: | ---: | ---: | ---: |"]
    for key in ("a1", "a2"):
        for line in (CU / f"{key}-seed433" / "train_list.jsonl").read_text().splitlines():
            r = json.loads(line)
            lines.append(f"| {label[key]} | {r['epoch'] + 1} | {r['samples']} | {r['unique']} | {r['original']} |")
    lines.append("")

    for sub in SUBSETS:
        lines += [f"## PVQD test · {sub.capitalize()}", "",
                  "| 模型 | PESQC2 | eSTOI | SI-SDR (dB) | fwSSNR (dB) |", "| --- | ---: | ---: | ---: | ---: |",
                  "| E0 Teacher | " + " | ".join(f"{subset_mean(e0, sub, m):.3f}" for m in METRICS) + " |"]
        for key, name in GROUPS:
            cells = [[subset_mean(runs[key, s], sub, m) for s in SEEDS] for m in METRICS]
            lines.append(f"| {name} | " + " | ".join(f"{mean(v):.3f} ± {stdev(v):.3f}" for v in cells) + " |")
        lines.append("")

    def seed_avg(key, metric):
        return {n: mean(float(runs[key, s][n][f"enhanced_{metric}"]) for s in SEEDS) for n in e0}

    lines += ["## 配对差与 95% CI（按说话人 bootstrap，1,000 次）", "",
              "| 比较 | 子集 | ΔSI-SDR (dB) [95% CI] | ΔeSTOI [95% CI] |", "| --- | --- | ---: | ---: |"]
    for key, ref in (("a1", "e1"), ("a2", "e2b"), ("a2", "e1")):
        for sub in ("pathological", "healthy"):
            cells = []
            for metric, digits in (("si_sdr", 3), ("estoi", 4)):
                a, b = seed_avg(key, metric), seed_avg(ref, metric)
                point, low, high, _ = bootstrap({n: a[n] - b[n] for n in e0}, e0, sub, rng)
                cells.append(f"{point:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
            lines.append(f"| {label[key]} − {label[ref]} | {sub} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## 病理/健康差距（健康 SI-SDR − 病理 SI-SDR，dB，PVQD test）", "",
              "| 模型 | 差距（3 seed 均值 ± std） |", "| --- | ---: |",
              f"| E0 Teacher | {subset_mean(e0, 'healthy', 'si_sdr') - subset_mean(e0, 'pathological', 'si_sdr'):.2f} |"]
    for key, name in GROUPS:
        gaps = [subset_mean(runs[key, s], "healthy", "si_sdr") - subset_mean(runs[key, s], "pathological", "si_sdr")
                for s in SEEDS]
        lines.append(f"| {name} | {mean(gaps):.2f} ± {stdev(gaps):.2f} |")
    lines.append("")

    def external(title, e0_record, path_of, n):
        lines.extend([f"## {title}：SI-SDR Δ E0（E0 = {si_sdr(e0_record):.3f} dB）", "",
                      "| 模型 | seed 433 | seed 434 | seed 435 | 均值 ± std |", "| --- | ---: | ---: | ---: | ---: |"])
        for key, name in GROUPS:
            values = [si_sdr(load(path_of(key, s), n)) - si_sdr(e0_record) for s in SEEDS]
            lines.append(f"| {name} | " + " | ".join(f"{v:+.3f}" for v in values) + f" | {mean(values):+.3f} ± {stdev(values):.3f} |")
        lines.append("")

    external("VB test（824 对）", load(VB / "e0"), lambda k, s: VB / k if (k, s) == ("e1", 433)
             else VB / "replication-20261210" / f"{k}-seed{s}", 824)
    external("Held-out LibriSpeech + WHAM!（796 对）", load(HO / "e0", 796), lambda k, s: HO / f"{k}-seed{s}", 796)

    vbdev_e0 = load(Path("e2b-20261210/vbdev/e0"), 770)
    lines += [f"## VB dev（770 对）：SI-SDR（E0 = {si_sdr(vbdev_e0):.3f} dB）", "",
              "| 模型 | seed 433 | seed 434 | seed 435 |", "| --- | ---: | ---: | ---: |"]
    for key, root in (("e1", "e2b-20261210/vbdev"), ("a1", CU / "vbdev"), ("e2b", "e2b-20261210/vbdev"), ("a2", CU / "vbdev")):
        cells = [load(Path(root) / f"{key}-seed{s}", 770) for s in SEEDS]
        lines.append(f"| {label[key]} | " + " | ".join(f"{si_sdr(c):.3f}" if c else "—" for c in cells) + " |")
    lines.append("")

    cats = sorted({r["diag_group"] for r in e0.values()} - {"healthy"})
    lines += ["## 病理组按诊断类别（PVQD test SI-SDR，dB，3 seed 均值）", "",
              "| 类别 | 条数 | E0 | " + " | ".join(n for _, n in GROUPS) + " |",
              "| --- | ---: | ---: | " + " | ".join("---:" for _ in GROUPS) + " |"]
    for cat in cats:
        names = [n for n, r in e0.items() if r["diag_group"] == cat]
        row = [cat, str(len(names)), f"{mean(float(e0[n]['enhanced_si_sdr']) for n in names):.2f}"]
        row += [f"{mean(seed_avg(k, 'si_sdr')[n] for n in names):.2f}" for k, _ in GROUPS]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    snr = {n: float(re.search(r"_snr=(-?\d+\.\d)", n).group(1)) for n in e0}
    lines += ["## PVQD test 按 SNR 分档（SI-SDR，dB，3 seed 均值）", "",
              "| 子集 | SNR 档 | 条数 | E0 | " + " | ".join(n for _, n in GROUPS) + " | A1 − E1 | A2 − E2b |",
              "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in GROUPS) + " | ---: | ---: |"]
    avg = {k: seed_avg(k, "si_sdr") for k, _ in GROUPS}
    for sub in ("pathological", "healthy"):
        for lo, hi in SNR_BINS:
            names = [n for n, r in e0.items() if lo <= snr[n] < hi and (r["diag_group"] == "healthy") == (sub == "healthy")]
            m = {k: mean(avg[k][n] for n in names) for k, _ in GROUPS}
            lines.append(f"| {sub} | [{lo}, {min(hi, 14):g}{']' if hi > 14 else ')'} | {len(names)} | "
                         f"{mean(float(e0[n]['enhanced_si_sdr']) for n in names):.2f} | "
                         + " | ".join(f"{m[k]:.2f}" for k, _ in GROUPS)
                         + f" | {m['a1'] - m['e1']:+.2f} | {m['a2'] - m['e2b']:+.2f} |")
    lines.append("")

    long_dir = Path("test-20261210/a1long-seed433")
    if list(long_dir.glob("**/scores.csv")):
        lt = read_scores(long_dir)
        e1 = runs["e1", 433]
        lines += ["## 探索：A1-long（seed 433，5 个真 epoch ≈ 6,150 步，不参与判定）", "",
                  "| 模型 | 健康 SI-SDR | 病理 SI-SDR | VB test Δ E0 | held-out Δ E0 |", "| --- | ---: | ---: | ---: | ---: |"]
        for name, rows, k in (("E1 FT seed 433", e1, "e1"), ("A1-long seed 433", lt, "a1long")):
            vb = load(VB / "e1" if k == "e1" else VB / "replication-20261210" / f"{k}-seed433", 824)
            ho = load(HO / f"{k}-seed433", 796)
            lines.append(f"| {name} | {subset_mean(rows, 'healthy', 'si_sdr'):.3f} | {subset_mean(rows, 'pathological', 'si_sdr'):.3f} "
                         f"| {si_sdr(vb) - si_sdr(load(VB / 'e0')):+.3f} | {si_sdr(ho) - si_sdr(load(HO / 'e0', 796)):+.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
