# Released checkpoints (Tracks B and C)

This folder holds the small checkpoints of Table 1 of the report: the Track B LoRA adapters and domain router (a few MB each) and the three Track C Conformer models (about 10 MB each). The full set is on Google Drive (link in the root README, section "Checkpoints"). Besides these files it contains the Track A checkpoints and the merged Track B checkpoints. The Drive folder uses the same subfolder names. Verify the files with `sha256sum -c SHA256SUMS`.

| Table 1 row | Run ID | Files | Needs |
|---|---|---|---|
| LoRA | `EXP03` | `B_unet_lora_router/exp03_lora/lora_adapter.pt` | pretrained U-Net |
| LoRA + noise re-mixing | `EXP08 DA1` | `B_unet_lora_router/exp08_lora_noise_remix/lora_adapter.pt` | pretrained U-Net |
| domain router (3 models) | `O1-3Way-DA1` | `B_unet_lora_router/domain_router/domain_router_3way.pt` (router, 2,563 params) and `vbd_expert_exp04_soft/moe_adapter.pt` (VBD expert: soft-gated mixture of 4 LoRA experts) | pretrained U-Net and EXP08 |
| Conformer, full fine-tuning | `Stage 1` | `C_conformer_mpsenet/stage1_finetune/best_combo.pt` | – |
| + noise re-mixing | `Stage 2` | `C_conformer_mpsenet/stage2_noise_remix/best_combo.pt` | – |
| + voice conditioning | `Stage 3B` | `C_conformer_mpsenet/stage3b_voice_conditioning/best_combo.pt` | – |

Next to each model are its training configuration (`*_config.json`, `train_meta.json` or `train_args.json`) and its training curves.

**How to load them.**
- **Track C**: pass `best_combo.pt` to `mp_senet_path/scripts/infer_mpsenet.py --ckpt` (Stages 1 and 2) or to `infer_stage3.py --ckpt` (Stage 3B).
- **Track B, EXP03 and EXP08**: the inference scripts in `moe_lora_storm/scripts/` take a *merged* checkpoint. Either download the merged `best.ckpt` from the Drive folder, or apply the adapter to the pretrained U-Net with `moe_lora_storm/sgmse/compose.py`.
- **Router**: run `moe_lora_storm/scripts/exp06_eval_o1_o2.py --mode o1_3way` with `--gate_ckpt` set to the router, `--moe_adapter` set to the VBD expert, and `--path_ckpt` set to the merged EXP08 checkpoint. The full call is in [`../moe_lora_storm/README.md`](../moe_lora_storm/README.md).
