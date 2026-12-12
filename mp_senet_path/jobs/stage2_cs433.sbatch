#!/bin/bash

#SBATCH --job-name=s2-cs433-dyn
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:30:00
#SBATCH --output=logs/stage2-cs433-%j.log

set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
EVAL_PY="${EVAL_PY:-$PROJECT_DIR/../moe_lora_storm/.venv_eval/bin/python}"
MANIFEST="${MANIFEST:-$PROJECT_DIR/data_cs433/pvqd_manifest_cs433.csv}"
OUT_RES="$PROJECT_DIR/results/cs433_official"

cd "$PROJECT_DIR"
mkdir -p logs "$OUT_RES"

source "$PROJECT_DIR/activate_mpsenet.sh"
set -u
nvidia-smi

SMOKE="${SMOKE:-0}"
INIT_CKPT="${INIT_CKPT:-dns}"
EPOCHS="${EPOCHS:-40}"
BS="${BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
GRAD_CKPT="${GRAD_CKPT:-0}"
BF16="${BF16:-1}"
LR="${LR:-1e-4}"
W_SISDR="${W_SISDR:-0.05}"
W_METRIC="${W_METRIC:-0.05}"
DISC_WARMUP="${DISC_WARMUP:-2}"
P_STATIC="${P_STATIC:-0.15}"
P_SPECMIX="${P_SPECMIX:-0.0}"         # Pure dynamic CHiME-3 tr noise aug (proven Stage 2 winner)
EVAL_EVERY="${EVAL_EVERY:-2}"
PATIENCE="${PATIENCE:-8}"
SEED="${SEED:-433}"
EVAL_ALL_DOMAINS="${EVAL_ALL_DOMAINS:-1}"

TAG="stage2_s2b_dynonly_mg_cs433"
if [[ "$SMOKE" == "1" ]]; then
    TAG="stage2_smoke_s2b_cs433"
fi

CKPT_DIR="$PROJECT_DIR/checkpoints/${TAG}"
ENH_BASE="$PROJECT_DIR/outputs/${TAG}"

echo "=================================================================="
echo "[stage2-cs433] TAG=$TAG | p_specmix=$P_SPECMIX | p_static=$P_STATIC | SMOKE=$SMOKE | seed=$SEED"
echo "=================================================================="

python -u scripts/train_stage2.py \
    --init_ckpt "$INIT_CKPT" \
    --manifest "$MANIFEST" \
    --out_dir "$CKPT_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BS" \
    --grad_accum "$GRAD_ACCUM" \
    --grad_checkpoint "$GRAD_CKPT" \
    --bf16 "$BF16" \
    --lr "$LR" \
    --w_sisdr "$W_SISDR" \
    --use_metricgan 1 \
    --w_metric "$W_METRIC" \
    --disc_warmup_epochs "$DISC_WARMUP" \
    --p_static "$P_STATIC" \
    --p_specmix "$P_SPECMIX" \
    --eval_every "$EVAL_EVERY" \
    --patience "$PATIENCE" \
    --pesq_jobs 4 \
    --preload 1 \
    --seed "$SEED" \
    --smoke "$SMOKE"

BEST_CKPT="$CKPT_DIR/best_combo.pt"
if [[ "$SMOKE" == "1" ]]; then
    SMOKE_RES="$PROJECT_DIR/results/cs433_official_smoke"
    ENH_DIR="${ENH_BASE}/pvqd_tt_smoke"
    SMOKE_MANIFEST="${SMOKE_RES}/${TAG}_smoke_manifest.csv"
    mkdir -p "$SMOKE_RES"

    python -u scripts/infer_mpsenet.py \
        --ckpt "$BEST_CKPT" \
        --manifest "$MANIFEST" \
        --split tt \
        --enhanced_dir "$ENH_DIR" \
        --max_files 10 \
        --write_smoke_manifest "$SMOKE_MANIFEST" \
        --device cuda

    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --dataset pvqd \
        --system "${TAG}_smoke" \
        --enhanced_dir "$ENH_DIR" \
        --manifest_override "$SMOKE_MANIFEST" \
        --out_dir "$SMOKE_RES" \
        --workers 4
else
    ENH_PVQD="${ENH_BASE}/pvqd_tt"
    python -u scripts/infer_mpsenet.py \
        --ckpt "$BEST_CKPT" \
        --manifest "$MANIFEST" \
        --split tt \
        --enhanced_dir "$ENH_PVQD" \
        --max_files 0 \
        --device cuda

    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --dataset pvqd \
        --system "$TAG" \
        --enhanced_dir "$ENH_PVQD" \
        --out_dir "$OUT_RES" \
        --workers 4

    if [[ "$EVAL_ALL_DOMAINS" == "1" ]]; then
        for ds in libri vbd; do
            ENH_DS="${ENH_BASE}/${ds}_tt"
            python -u scripts/infer_mpsenet.py \
                --ckpt "$BEST_CKPT" \
                --dataset "$ds" \
                --split tt \
                --enhanced_dir "$ENH_DS" \
                --max_files 0 \
                --device cuda

            PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
                --dataset "$ds" \
                --system "$TAG" \
                --enhanced_dir "$ENH_DS" \
                --out_dir "$OUT_RES" \
                --workers 4
        done
    fi

    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --summarize_all \
        --out_dir "$OUT_RES" \
        --workers 4
fi

echo "[stage2-cs433] DONE!"
