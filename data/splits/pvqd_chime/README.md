# PVQD-CHiME 说话人独立划分（全组共用）

数据：导师 Drive `pvqd_enh_chime/audio/tt/{clean,noisy}`，共 1763 对，296 位说话人。clean 和 noisy 文件名一一对应，CSV 同时适用。
VoiceBank-DEMAND 继续用官方划分。

为什么只用 `tt`：导师的生成脚本 `create_data_noisetype_name.py` 对 pvqd 写的是
`speech_lists = {split: glob("/idiap/temp/mhou/PVQD/6sentences/*.wav") ...}  ### for now use the dataset as a whole`，
默认 `--splits tt`。也就是说 `tt` 就是把 6sentences 里的全部 1763 条干净语音各加一次 CHiME 噪声（SNR -6~14 dB，seed 100）得到的，
没有单独的 tr/cv。6sentences 和 tt 是同一批说话人和句子，所以我们按说话人切 `tt` 就等于切整个 PVQD。

## 规则
- 按说话人切，同一个人只出现在一个集合（脚本里有断言检查）。
- 固定种子 seed=433，约 70/15/15（按说话人）。
- 按「诊断大类 × 性别」分层；每个诊断大类在 test 里至少 1 人。
- 健康 = ID 以 BL 开头，或 Diagnosis 为 "N"。"Y" = 有病但未写具体诊断。
- 混合诊断（如 "Atrophy, MTD"）归到第一个提到的病种。原始诊断保留在 `diagnosis` 列。

## 结果
| 集合 | 说话人 | 文件 |
|---|---|---|
| train | 206 | 1230 |
| val | 45 | 269 |
| test | 45 | 264 |

性别（说话人）：train F138/M68，val F28/M17，test F29/M16。
各诊断大类分布见 `split_summary.txt`。注意 other_disorder 在 test 里只有 1 人 1 条，按大类报结果时这一类不太可靠。

## 文件
- `pvqd_chime_{train,val,test}.csv`：filename, speaker_id, diagnosis, diag_group, gender
- `pvqd_speakers_split.csv`：每位说话人的划分、性别、年龄、诊断
- `split_summary.txt`：统计
- `make_pvqd_split.py`：复现脚本（Python 3.8 可跑，需要 pandas + openpyxl）
- `clean_file_list.txt`：Drive 上 clean 文件夹的文件名列表

复现：
```
python make_pvqd_split.py --demographics Demographics.xlsx --audio_dir <.../audio/tt/clean> --out_dir splits
```
