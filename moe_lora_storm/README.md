# Track B: LoRA adapters and a domain router on the frozen StoRM U-Net

This track keeps the pretrained NCSN++M U-Net of StoRM frozen and trains only small additions to it. It asks two questions. First, can low-rank adapters match full fine-tuning? Second, can a router that picks one specialised model per input avoid forgetting? The report covers the method in Section 3.2 and the results in Section 4.2.

- **LoRA** (`EXP03`). A rank-4 low-rank update is added to every convolution in the residual blocks. Only these 428,544 parameters (1.6% of the model) are trained, on the 1,230 PVQD training clips.
- **Noise re-mixing** (`EXP08 DA1`). The same LoRA configuration, trained from the base model again, but with probability 0.85 each training clip is re-mixed on the fly with a new segment from the nine CHiME-3 *training* sessions (same SNR range, −6 to 14 dB). The model thus sees more noise variety from the same speech.
- **Domain router** (`O1-3Way-DA1`). A linear classifier with 2,563 parameters reads the averaged bottleneck features of the frozen U-Net and sends each input to one of three models:
  - the pretrained U-Net (for Libri-CHiME3-like input);
  - a VBD expert (`EXP04`): a soft-gated mixture of 4 rank-2 LoRA experts on the decoder, trained on VBD training audio;
  - the patient model `EXP08`.

  It is trained to recognise PVQD, VBD and Libri-CHiME3 *training* inputs.

The code is a copy of StoRM's `sgmse` package extended with these modules: `lora.py`, `lora_moe.py` (EXP04), `data_aug.py` (noise re-mixing), `compose.py` (merging an adapter into the base model), `voice_film.py` (EXP07C) and `s3_gated.py` (EXP05). [`../storm/`](../storm/) stays as the Track A copy.

## Which experiment is which

| Run ID | Training script | In the report |
|---|---|---|
| `B0`, `B1` | – (noisy input; pretrained U-Net, same as `E0`) | Table 1 |
| `EXP03` | `train_lora.py` | Table 1 (LoRA) |
| `EXP08 DA1` | `train_exp08_da.py` | Table 1 (LoRA + noise re-mixing) |
| `EXP04` (soft) | `train_lora_moe.py` (`ROUTING=soft`) | VBD expert inside the router; Table 4 |
| `O1-3Way-DA1` | `scripts/exp06_train_domain_gate.py` | Table 1 (domain router), Table 3 (routing decisions) |
| `EXP02` | `train_finetune.py` | Table 5 (full fine-tuning, single seed) |
| `EXP07C` | `train_exp07_voice_film.py` | Table 5 (U-Net + WavLM conditioning) |
| `EXP04` (top-2, single r8), `EXP05`, `O1-3Way-LoRA`, `O1-B1-2way` | `train_lora_moe.py`, `train_lora.py`, `train_exp05_s3_gated.py`, `exp06_*` | exploratory, not in the report |

All Track B runs were trained once, with training seed 42 (`SEED` in the jobs). The PVQD split itself is the shared seed-433 split.

## Setup

1. **Environment.** Python 3.8 from [`../requirements-kuma-lock.txt`](../requirements-kuma-lock.txt) in `.venv`, plus the metric environment from [`../requirements-eval.txt`](../requirements-eval.txt) in `.venv_eval`. `activate_storm.sh` loads the Kuma modules and activates `.venv`. `jobs/build_storm.sbatch` compiles StoRM's two CUDA operators once.
2. **Base model.** Put the pretrained `wsj0_chime3_ncsnppm.ckpt` in `checkpoints/` (source and sha256 in the root README).
3. **Data**, in `datasets/` (paths are the script defaults):

| Data | How |
|---|---|
| PVQD-CHiME (`pvqd_enh_chime`) | `python scripts/prepare_pvqd_cs433.py` builds `datasets/pvqd_split_cs433/` and `pvqd_manifest_cs433.csv` from `../data/splits/pvqd_chime/` |
| VoiceBank-DEMAND, 16 kHz | `sbatch jobs/prepare_vbd_16k.sbatch` (`scripts/prepare_vbd_16k.py`). It reads the 16 kHz parquet release of VBD from Hugging Face in `datasets/vbd_raw/hf_16k/data/` and keeps p226 and p287 for validation. |
| Libri-CHiME3 | `python scripts/prepare_libri_chime3.py` mixes LibriSpeech with CHiME-3 background noise. It builds training and validation sets for the router and a 500-clip test set from 40 unseen test-clean speakers. |
| CHiME-3 backgrounds | `datasets/chime3_noise_raw/CHiME3/data/audio/16kHz/backgrounds/`. Noise re-mixing uses only the nine training sessions. |
| WavLM features (EXP07C only) | `python scripts/exp07_extract_wavlm_cache.py` (run once with `--download_only` on a node with internet access) |

## Reproduction (EPFL Kuma, `mig24gb` partition)

```bash
cd moe_lora_storm
# 1. Train the PVQD models (one job each; SMOKE=1 runs a short check)
MODE=lora_r4   sbatch jobs/cs433_wave1_train.sbatch    # EXP03
MODE=da1_noise sbatch jobs/cs433_wave1_train.sbatch    # EXP08 DA1
MODE=fullft    sbatch jobs/cs433_wave1_train.sbatch    # EXP02 (appendix)
MODE=exp07c    sbatch jobs/cs433_wave1_train.sbatch    # EXP07C (appendix)
# 2. Train the VBD expert (EXP04, soft routing over 4 rank-2 experts)
sbatch jobs/exp04_lora_moe.sbatch
# 3. Train the router and run the routed systems on PVQD, VBD and Libri-CHiME3
sbatch jobs/cs433_wave2_zeroshot_and_o1.sbatch
# 4. Score everything with the four metrics; write the summaries in results/cs433_official_metrics/
sbatch jobs/cs433_eval_official.sbatch
```

Each LoRA run saves `lora_adapter.pt` (the adapter alone) and `best.ckpt` (the adapter merged into the U-Net). The inference scripts read `best.ckpt`. The router run (step 3) calls

```bash
python scripts/exp06_eval_o1_o2.py --mode o1_3way --ckpt checkpoints/wsj0_chime3_ncsnppm.ckpt \
    --gate_ckpt checkpoints/cs433_exp06_domain_gate/domain_router_3way.pt \
    --path_ckpt checkpoints/cs433_exp08_da1_noise/best.ckpt \
    --moe_adapter checkpoints/exp04_vbd_moe_soft_e4_r2_lr3e-4/moe_adapter.pt \
    --manifest <manifest.csv> --split tt --test_dir <noisy dir> --tau 0.5 --conf_tau 0.5 \
    --enhanced_dir <out dir> --routing_csv <routing log>
```

**Using our checkpoints instead of training.** [`../weights/B_unet_lora_router/`](../weights/README.md) holds the adapters, the VBD expert and the router. The merged `best.ckpt` files are in the Google Drive folder (root README, "Checkpoints").

## Results

`results/cs433_official_metrics/` holds the per-clip scores of every system on PVQD test (`pvqd/`), VBD test (`vbd/`) and Libri-CHiME3 test (`libri/`). Next to them are summaries: by health status, by diagnosis, by input SNR, on the balanced 16-speaker subset, and across domains. `gate_routing_by_status.json` records where the router sent the PVQD clips. Note that `summary_report.md` and `paired_bootstrap_ci.json` use *clip-level* paired tests. The report uses speaker-level tests (root README, "Evaluation protocol").
