# Adapting Speech Enhancement to Dysphonic Voices without Forgetting Healthy Speech

EPFL CS-433 Machine Learning, Project 2 · ML4Science project with the [Idiap Research Institute](https://www.idiap.ch/)

**Authors:** Yiming Gao (yiming.gao@epfl.ch), Kunyang Wang (kunyang.wang@epfl.ch), Ziyi Wang (zi.wang@epfl.ch)

**Supervised by:** [Mingchi Hou](https://www.idiap.ch/en/people/mingchi-hou-2032) (Idiap Research Institute)

**Report:** [`report/report.pdf`](report/report.pdf)

<p align="center"><img src="figures/fig1_overview.png" width="100%" alt="Overview: the task (help dysphonic patients without forgetting healthy speech) and the three adaptation tracks"></p>

Speech enhancement models are trained on healthy speech, and they work worse for people with voice disorders (dysphonia). Fine-tuning on a small clinical corpus closes much of this gap, but the model then gets worse on the healthy speech it was built for. We built one speaker-disjoint benchmark and used it to compare three ways of adapting a pretrained enhancer. Each method is scored on two things: its **gain on unseen patients** and its **loss on healthy speech** (forgetting).

| Track | Starting model | What is trained | Code |
|---|---|---|---|
| **A** | StoRM NCSN++M U-Net (27.3M) | all weights; knowledge distillation from the frozen original model | [`scripts/`](scripts/README.md) |
| **B** | the same U-Net, frozen | LoRA adapters (0.43M); noise re-mixing; a router that picks one of three models per input | [`moe_lora_storm/`](moe_lora_storm/README.md) |
| **C** | MP-SENet Conformer (2.26M) | all weights; noise re-mixing; a voice encoder fed with a ≈2 s recording of the speaker | [`mp_senet_path/`](mp_senet_path/README.md) |

**Findings.**
- Full fine-tuning raises patient SI-SDR by 3.6 dB, but VoiceBank-DEMAND (VBD), the healthy benchmark, drops by 3.2 dB.
- Distilling the original model on unlabeled healthy audio keeps VBD within 0.11 dB of the pretrained model and costs only 0.19 dB on patients.
- LoRA adapters that train 1.6% of the weights match full fine-tuning. The router keeps healthy-speech quality, but only on the domains it was trained for.
- The compact Conformer gives the best patient scores (13.6 dB), but it also forgets. Conditioning it on the speaker's voice adds only 0.03 dB.
- In every method, a gap of about 2 dB remains between healthy and dysphonic speakers.

---

## Main results

Report Table 1. *Patients*: 168 test clips from 29 unseen dysphonic speakers. *Healthy*: 96 clips from 16 healthy speakers of the same corpus. *Gap*: healthy minus patient SI-SDR (smaller is fairer). *ΔVBD*: change in VBD SI-SDR relative to the pretrained U-Net (negative means forgetting). SI-SDR, Gap and ΔVBD are in dB.

| System | Run ID | Trained params | Patients SI-SDR | PESQ | ESTOI | Healthy SI-SDR | Gap | ΔVBD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Noisy input | `B0` | – | 3.91 | 1.65 | 0.522 | 4.26 | 0.35 | −6.28 |
| U-Net, pretrained | `E0` / `B1` | 0 | 9.12 | 2.18 | 0.672 | 12.74 | 3.62 | 0.00 |
| ***Track A**: U-Net, all weights trained (mean of 3 seeds)* | | | | | | | | |
| full fine-tuning | `E1` | 27.3M | 12.73 | 2.56 | 0.724 | 14.83 | 2.10 | −3.22 |
| + distillation on healthy audio ‡ | `E2b` | 27.3M | 12.54 | 2.56 | 0.722 | 14.74 | 2.20 | −0.11 |
| ***Track B**: U-Net frozen, LoRA adapters trained (1 seed)* | | | | | | | | |
| LoRA | `EXP03` | 0.43M | 12.64 | 2.58 | 0.721 | 14.73 | 2.09 | −3.18 |
| LoRA + noise re-mixing | `EXP08 DA1` | 0.43M | 12.85 | 2.63 | 0.733 | 15.05 | 2.20 | −3.30 |
| domain router (3 models) ‡ | `O1-3Way-DA1` | 0.97M | 12.67 | 2.60 | 0.730 | 15.03 | 2.36 | +5.37 |
| ***Track C**: compact Conformer, all weights trained (1 seed)* | | | | | | | | |
| pretrained, no adaptation § | `Stage 0` | 0 | 11.39 | 3.00 | 0.733 | 14.62 | 3.23 | +5.19 |
| full fine-tuning § | `Stage 1` | 2.26M | 13.37 | 3.20 | 0.777 | 15.56 | 2.19 | −2.50 |
| + noise re-mixing § | `Stage 2` | 2.26M | 13.57 | 3.24 | 0.781 | 15.70 | 2.13 | −2.90 |
| + voice conditioning § | `Stage 3B` | 2.66M | **13.60** | **3.26** | **0.782** | **15.75** | 2.15 | −2.53 |

‡ Uses VBD *training* audio (never its test speakers). § The Conformer's pretraining data include VCTK speech, the source of VBD.

ΔVBD is always computed against the pretrained U-Net *scored in the same pipeline*: Track A resamples the official 48 kHz VBD audio on the fly (pretrained U-Net: 14.17 dB), while Tracks B and C read a 16 kHz release of VBD from Hugging Face (14.73 dB; see [Data](#data)). The noisy-input row uses the pipeline of Tracks B and C; in Track A's pipeline it would be −5.72 dB. Absolute VBD scores from different tracks should not be compared.

<p align="center"><img src="figures/fig2_tradeoff_clean.png" width="520" alt="Patient SI-SDR versus change in VBD SI-SDR for every system"></p>

<p align="center"><sub><b>Report Fig. 2.</b> Up is better on unseen patients, right is better on VBD. Fine-tuning moves the U-Net up and to the left (forgetting). Distillation on healthy audio stays near the no-forgetting line. The router lies to the right because its VBD expert was trained on VBD.</sub></p>

All report figures are in [`figures/`](figures/) (PDF and PNG). The run IDs are the names used in the code and in report Table 2.

---

## Where to start

| I want to… | Go to |
|---|---|
| reproduce Track A (fine-tuning, distillation) | [`scripts/README.md`](scripts/README.md) |
| reproduce Track B (LoRA, noise re-mixing, router) | [`moe_lora_storm/README.md`](moe_lora_storm/README.md) |
| reproduce Track C (Conformer, voice conditioning) | [`mp_senet_path/README.md`](mp_senet_path/README.md) |
| use our trained models | [Checkpoints](#checkpoints) |
| check a number in the report | per-clip scores: Track A in [`results/kuma/`](results/kuma/README.md), Track B in `moe_lora_storm/results/cs433_official_metrics/`, Track C in `mp_senet_path/results/cs433_official/` |

## Repository layout

```text
CS433_Project2/
├── report/report.pdf            final report
├── data/splits/pvqd_chime/      speaker-disjoint PVQD split shared by all tracks (seed 433)
├── figures/                     figures of the report
├── weights/                     small released checkpoints, Tracks B and C (36 MB)
├── scripts/                     Track A: data preparation, training, evaluation, tables
├── storm/                       Track A: StoRM source (third-party, see below)
├── results/kuma/                Track A: per-clip scores and validation-based selection
├── results/analysis/balanced16/ gender-balanced 16-speaker test subset (appendix)
├── moe_lora_storm/              Track B: StoRM copy + LoRA / router code, jobs, results
├── mp_senet_path/               Track C: MP-SENet wrapper, training stages, jobs, tests, results
├── docs/report/                 working notes of the tracks (report/report.pdf takes precedence)
├── requirements-kuma-lock.txt   environment for Tracks A and B
└── requirements-eval.txt        environment for the metrics
```

---

## Setup

All experiments ran on the EPFL Kuma cluster, on one 22 GB NVIDIA H100 MIG slice with 4 CPU cores (`module load gcc/13.2.0 cuda/12.4.1 ffmpeg/6.1.1`). StoRM and MP-SENet need different Python versions, so there are three environments:

| Environment | Used for | Python | Spec |
|---|---|---|---|
| StoRM | Tracks A and B (training, inference; Track A also scores here) | 3.8 | [`requirements-kuma-lock.txt`](requirements-kuma-lock.txt) (torch 2.4.1+cu124, pytorch-lightning 1.8.3) |
| MP-SENet | Track C (training, inference) | 3.10 | [`mp_senet_path/requirements-mpsenet-lock.txt`](mp_senet_path/requirements-mpsenet-lock.txt) (torch 2.5.1+cu124) |
| Metrics | scoring of Tracks B and C | 3.10 | [`requirements-eval.txt`](requirements-eval.txt) (pesqc2 0.0.4, pystoi 0.4.1, pysepm) |

```bash
uv venv --python 3.8  .venv      && uv pip install --python .venv/bin/python      -r requirements-kuma-lock.txt
uv venv --python 3.10 .venv_eval && uv pip install --python .venv_eval/bin/python -r requirements-eval.txt
```

The StoRM U-Net compiles two small CUDA operators on first use, so `gcc` and `cuda` must be loaded (`moe_lora_storm/activate_storm.sh` does this). Setting `STORM_NATIVE_OPS=1`, as Track A does, uses equivalent pure-PyTorch operators instead. `mp_senet_path/activate_mpsenet.sh` sets up Track C. Track-specific details are in each track's README.

## Data

No audio is included in this repository. Every corpus can be downloaded from the source below; each track's README says where to put it.

| Corpus | Role | Source |
|---|---|---|
| PVQD-CHiME (`pvqd_enh_chime`, 1,763 clean/noisy pairs, 16 kHz) | the clinical clips of all three splits (see below) | **[Google Drive: `pvqd_enh_chime`](https://drive.google.com/drive/folders/1an_SX9I2ID7VW4hmjFQkZDYScRIP8f5Z?usp=sharing)**, made by the host lab |
| PVQD (Walden, *J. Voice* 2022) | original recordings of these clips: dysphonic speakers and healthy controls | [The Voice Foundation](https://voicefoundation.org/health-science/videos-education/pvqd/), [Mendeley Data, version 1](https://data.mendeley.com/datasets/9dz247gnyb/1) (CC BY 4.0) |
| CHiME-3 background noise | noise of the PVQD-CHiME mixtures, of noise re-mixing (9 training sessions only) and of Libri-CHiME3 | [CHiME Challenge](https://www.chimechallenge.org/datasets/chime3noise); files on Hugging Face: [`chimechallenge/chime3-background-noise`](https://huggingface.co/datasets/chimechallenge/chime3-background-noise) (CC BY 4.0) |
| VoiceBank-DEMAND, 48 kHz (Track A) | healthy benchmark; healthy training audio for `E2b` | the official release on [Edinburgh DataShare](https://doi.org/10.7488/ds/2117): `{clean,noisy}_trainset_28spk_wav.zip` and `{clean,noisy}_testset_wav.zip` |
| VoiceBank-DEMAND, 16 kHz (Tracks B and C) | healthy benchmark; training audio of the router and its VBD expert (Track B) | [Hugging Face: `JacobLinCool/VoiceBank-DEMAND-16k`](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k) (CC BY 4.0): the same 11,572 training and 824 test clips at 16 kHz. Also needs `logfiles.zip` (noise type and SNR of each clip) from the official release. |
| LibriSpeech dev-clean and test-clean | healthy speech: dev-clean for the router's training and validation sets (Libri-CHiME3), test-clean for the Libri-CHiME3 and Libri+WHAM! test sets | [OpenSLR 12](https://www.openslr.org/12) |
| WHAM! noise | noise of the held-out Libri+WHAM! set (Track A, appendix) | [wham.whisper.ai](http://wham.whisper.ai/) |

**PVQD-CHiME.** The host lab cut the six CAPE-V sentences out of the PVQD recordings, resampled them to 16 kHz and mixed each clip once with CHiME-3 background noise (bus, café, pedestrian area, street) at an SNR drawn uniformly from −6 to 14 dB. `log_stats.txt` in the Drive folder lists the mixing parameters. The segmentation and mixing scripts are not part of this repository. Each file name contains the noise type and the SNR drawn for that clip, for example `BL01_ENSS_away_0_noise=CAF_snr=2.2.wav`, and the split CSVs list these exact names. Mixing PVQD again would give other SNRs and other names, so use the files from the Drive folder. Place the folder so that its `audio/tt/` (with `clean/` and `noisy/`) is at `moe_lora_storm/datasets/pvqd_enh_chime_original/audio/tt/`: this is the default path of Tracks B and C, and Track A takes the path as an argument. `Ratings Spreadsheets/Demographics.xlsx` is part of the PVQD release and is needed only to regenerate the split.

**Split.** [`data/splits/pvqd_chime/`](data/splits/pvqd_chime/README.md) fixes one speaker-disjoint split for the whole team, stratified by diagnosis and gender with seed 433: 206 speakers / 1,230 clips for training, 45 / 269 for validation, 45 / 264 for test. It can be regenerated with `scripts/data/make_pvqd_split.py`. The scripts that build the derived sets (VBD at 16 kHz, Libri-CHiME3, Libri+WHAM!) are listed in the README of the track that uses them.

## Checkpoints

| Where | Content |
|---|---|
| [`weights/`](weights/README.md) (in this repository, 36 MB) | Track B LoRA adapters, router and VBD expert; Track C models. Enough to reproduce every Track B and C row of the table above. |
| **[Google Drive: `CS433_P2_checkpoints`](https://drive.google.com/drive/folders/1jY-e1o2_DtOLL7Qv8QLQJdGi_mV5uagd)** (5.6 GB) | everything in `weights/`, plus the Track A checkpoints (`E1` and `E2b`, 3 seeds each) and the merged Track B checkpoints that the inference scripts read directly. Its README maps every file to its table row and says, for Track A, whether the `raw` or `ema` weights were selected. |

Both places include a `SHA256SUMS` file. Checkpoints of systems that appear only in the appendix are available on request.

Base models (not redistributed here):

| Used by | Model | Source |
|---|---|---|
| Tracks A, B | StoRM NCSN++M, predictive, trained on WSJ0+CHiME3 | `NCSN++M/` in the [StoRM checkpoints](https://drive.google.com/drive/folders/1ExFm97obaXTYFoBApWjbK_ypxTP-Cgdq) ([sp-uhh/storm](https://github.com/sp-uhh/storm)). Our scripts call it `wsj0_chime3_ncsnppm.ckpt`. sha256 `9a2613ef9b0dcab5c8c5b2a58897e76535cb5beeb3206e4078e28406ed1b052e` |
| Track C | MP-SENet `g_best_dns` (`g_best_vb` for the appendix) | `best_ckpt/` of [yxlu-0102/MP-SENet](https://github.com/yxlu-0102/MP-SENet), commit `89932cf` |
| Track B, `EXP07C` (appendix) | WavLM-Base | downloaded by `moe_lora_storm/scripts/exp07_extract_wavlm_cache.py` |

## Evaluation protocol

**Metrics.** All tracks use the same four metrics: SI-SDR (mean-centred), wideband PESQ (`pesqc2`, ITU-T P.862.2), ESTOI (`pystoi`, `extended=True`) and fwSSNR (`pysepm.fwSNRseg`). Each track has its own copy of the scoring code (`scripts/evaluate.py`, `moe_lora_storm/scripts/eval_cs433_official.py`, `mp_senet_path/scripts/eval_cs433_official.py`). On the 264 noisy test inputs, the copies agree to within 1e-4 dB SI-SDR and exactly in PESQ.

**Statistics.** Each test speaker contributes up to six clips, so clips are not independent. The report compares systems with a paired bootstrap over *speakers* (10,000 resamples) and exact Wilcoxon tests on per-speaker means (report Table 9). The `summary_report.md` and `paired_*` files written by the Track B and C evaluators contain *clip-level* tests, whose p-values are much smaller and are not the ones quoted in the report.

---

## Third-party code

| Code | License | Where | Our changes |
|---|---|---|---|
| [sp-uhh/storm](https://github.com/sp-uhh/storm) (StoRM / SGMSE) | MIT | `storm/` (upstream commit `257e963`), used by Track A | a `STORM_NATIVE_OPS=1` switch in `sgmse/backbones/ncsnpp_utils/op/{fused_act,upfirdn2d}.py` that uses the existing pure-PyTorch operators instead of compiling CUDA ones; an unused `pypapi` import removed from `enhancement.py` |
| the same | MIT | `moe_lora_storm/` (`sgmse/`, `train.py`, `enhancement.py`), used by Track B | the same switch; an adapted `sgmse/model.py`; new modules (`lora.py`, `lora_moe.py`, `compose.py`, `data_aug.py`, `voice_film.py`, `s3_gated.py`) and training scripts (`train_*.py`) |
| [yxlu-0102/MP-SENet](https://github.com/yxlu-0102/MP-SENet) | MIT | cloned into `mp_senet_path/external/` (not in git), used by Track C | wrapped in `mp_senet_path/src/model_wrapper.py`, which also fixes an attention-axis (`batch_first`) bug that breaks batched inference upstream |

Datasets and methods are cited in the report. How we used AI tools is described in Appendix A of the report.

## Acknowledgements

We sincerely thank [Mingchi Hou](https://www.idiap.ch/en/people/mingchi-hou-2032) (Idiap Research Institute) for her guidance throughout this project: for her help in formulating the experimental plan, her suggestions on models and datasets, and her careful review of the final report.
