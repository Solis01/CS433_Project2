#!/bin/bash

#SBATCH --job-name=exp04-s1-r8
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=logs/exp04-stage1-single-r8-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

source activate_storm.sh
nvidia-smi

OUT_DIR="${OUT_DIR:-checkpoints/exp04_vbd_single_lora_r8}"
VBD_ENH_DIR="${VBD_ENH_DIR:-outputs/exp04_vbd_single_lora_r8/vbd_tt}"
VBD_RES_DIR="${VBD_RES_DIR:-results/exp04_vbd_single_lora_r8_vbd}"
PVQD_ENH_DIR="${PVQD_ENH_DIR:-outputs/exp04_vbd_single_lora_r8/pvqd_tt}"
PVQD_RES_DIR="${PVQD_RES_DIR:-results/exp04_vbd_single_lora_r8_pvqd}"

echo "[Stage 1] Training parameter-matched Single LoRA (dec_all, E=1, r=8, alpha=16 -> 538,624 = 1.970%)"
echo "[Stage 1] BS=${BS:-8} ACCUM=${ACCUM:-1} LR=${LR:-3e-4} EXTRA_ARGS=${EXTRA_ARGS:-<none>}"

python -u train_lora.py \
    --ckpt "${TRAIN_CKPT:-checkpoints/wsj0_chime3_ncsnppm.ckpt}" \
    --base_dir "${BASE_DIR:-datasets/vbd_16k/audio}" \
    --out_dir "$OUT_DIR" \
    --log_name "$(basename "$OUT_DIR")" \
    --target dec_all \
    --rank 8 \
    --alpha 16 \
    --lora_dropout 0.05 \
    --lr "${LR:-3e-4}" \
    --batch_size "${BS:-8}" \
    --accumulate_grad_batches "${ACCUM:-1}" \
    --max_epochs "${EPOCHS:-20}" \
    --patience "${PATIENCE:-5}" \
    --num_workers "${NW:-4}" \
    --num_eval_files "${NUM_EVAL:-8}" \
    --precision 32 \
    --seed "${SEED:-42}" \
    ${EXTRA_ARGS:-}

# Skip test evaluation when running --dry_run
if [ ! -f "$OUT_DIR/best.ckpt" ]; then
    echo "[Stage 1] No $OUT_DIR/best.ckpt (likely --dry_run), stopping here."
    exit 0
fi

echo "[Stage 1] Evaluating on VBD tt (824 utts)..."
python -u scripts/exp01_enhance.py \
    --ckpt "$OUT_DIR/best.ckpt" \
    --manifest datasets/vbd_manifest.csv \
    --split tt \
    --test_dir datasets/vbd_16k/audio/tt/noisy \
    --enhanced_dir "$VBD_ENH_DIR"

python -u scripts/eval_metrics_general.py \
    --manifest datasets/vbd_manifest.csv \
    --split tt \
    --enhanced_dir "$VBD_ENH_DIR" \
    --results_dir "$VBD_RES_DIR" \
    --system B4_vbd_single_r8 \
    --out_prefix vbd_single_r8

echo "[Stage 1] Evaluating zero-shot transfer on PVQD tt (264 utts)..."
python -u scripts/exp01_enhance.py \
    --ckpt "$OUT_DIR/best.ckpt" \
    --manifest datasets/pvqd_manifest.csv \
    --split tt \
    --test_dir datasets/pvqd_split/audio/tt/noisy \
    --enhanced_dir "$PVQD_ENH_DIR"

python -u scripts/eval_metrics_general.py \
    --manifest datasets/pvqd_manifest.csv \
    --split tt \
    --enhanced_dir "$PVQD_ENH_DIR" \
    --results_dir "$PVQD_RES_DIR" \
    --system B4_vbd_single_r8 \
    --out_prefix pvqd_single_r8

echo "[Stage 1] All done."
