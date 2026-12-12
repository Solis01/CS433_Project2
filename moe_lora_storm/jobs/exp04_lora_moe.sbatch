#!/bin/bash

#SBATCH --job-name=exp04-moe
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=logs/exp04-moe-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source activate_storm.sh
nvidia-smi

OUT_DIR="${MOE_OUT_DIR:-checkpoints/exp04_vbd_moe_soft_e4_r2_lr3e-4}"
mkdir -p "$OUT_DIR"

echo "[exp04-moe] OUT_DIR=$OUT_DIR"
echo "[exp04-moe] ROUTING=${ROUTING:-soft} E=${NUM_EXPERTS:-4} r=${LORA_RANK:-2} alpha=${LORA_ALPHA:-4} gate_hidden=${GATE_HIDDEN:-0} shared_enc=${SHARED_ENC_RANK:-0}"
echo "[exp04-moe] LR=${LR:-3e-4} LR_GATE=${LR_GATE:-${LR:-3e-4}} BS=${BS:-8} ACCUM=${ACCUM:-1} LAMBDA_BAL=${LAMBDA_BAL:-0.5}"
echo "[exp04-moe] EXTRA_ARGS=${EXTRA_ARGS:-<none>}"

python -u train_lora_moe.py \
    --ckpt "${TRAIN_CKPT:-checkpoints/wsj0_chime3_ncsnppm.ckpt}" \
    --base_dir "${BASE_DIR:-datasets/vbd_16k/audio}" \
    --out_dir "$OUT_DIR" \
    --log_name "$(basename "$OUT_DIR")" \
    --num_experts "${NUM_EXPERTS:-4}" \
    --rank "${LORA_RANK:-2}" \
    --alpha "${LORA_ALPHA:-4}" \
    --lora_dropout "${LORA_DROPOUT:-0.05}" \
    --routing "${ROUTING:-soft}" \
    --gate_hidden "${GATE_HIDDEN:-0}" \
    --temperature "${TEMP:-1.0}" \
    --noisy_gate_std "${NOISY_GATE_STD:-0.0}" \
    --shared_enc_rank "${SHARED_ENC_RANK:-0}" \
    --lambda_bal "${LAMBDA_BAL:-0.5}" \
    --lambda_z "${LAMBDA_Z:-1e-3}" \
    --lambda_ent "${LAMBDA_ENT:-0.0}" \
    --lr "${LR:-3e-4}" \
    --lr_gate "${LR_GATE:-${LR:-3e-4}}" \
    --batch_size "${BS:-8}" \
    --accumulate_grad_batches "${ACCUM:-1}" \
    --max_epochs "${EPOCHS:-20}" \
    --patience "${PATIENCE:-5}" \
    --num_workers "${NW:-4}" \
    --num_eval_files "${NUM_EVAL:-8}" \
    --precision 32 \
    --seed "${SEED:-42}" \
    ${EXTRA_ARGS:-}

echo "[exp04-moe] done, exported artifacts:"
ls -lh "$OUT_DIR"/moe_adapter.pt "$OUT_DIR"/moe_config.json "$OUT_DIR"/training_curves.csv
