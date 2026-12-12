#!/bin/bash

#SBATCH --job-name=s3-cs433-film
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/stage3-cs433-%j.log

set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
EVAL_PY="${EVAL_PY:-$PROJECT_DIR/../moe_lora_storm/.venv_eval/bin/python}"
MANIFEST="${MANIFEST:-$PROJECT_DIR/data_cs433/pvqd_manifest_cs433.csv}"
OUT_RES="$PROJECT_DIR/results/cs433_official"
DEFAULT_S2_CKPT="$PROJECT_DIR/checkpoints/stage2_s2b_dynonly_mg_cs433/best_combo.pt"

cd "$PROJECT_DIR"
mkdir -p logs "$OUT_RES"

source "$PROJECT_DIR/activate_mpsenet.sh"
set -u
nvidia-smi

SMOKE="${SMOKE:-0}"
EXP_MODE="${EXP_MODE:-s3b}"           # s3b (unified enrollment+blind) | s3a (blind only)
INIT_CKPT="${INIT_CKPT:-$DEFAULT_S2_CKPT}"
EPOCHS="${EPOCHS:-20}"
FREEZE_BB="${FREEZE_BB:-2}"
BS="${BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
GRAD_CKPT="${GRAD_CKPT:-0}"
BF16="${BF16:-1}"
BB_LR="${BB_LR:-3e-5}"
COND_LR="${COND_LR:-3e-4}"
P_DROP_ENROLL="${P_DROP_ENROLL:-0.25}"
EVAL_EVERY="${EVAL_EVERY:-2}"
PATIENCE="${PATIENCE:-6}"
SEED="${SEED:-433}"
EVAL_ALL_DOMAINS="${EVAL_ALL_DOMAINS:-1}"

# In SMOKE mode, if full Stage 2 cs433 ckpt isn't trained yet, fall back to Stage 2 smoke or dns
if [[ "$SMOKE" == "1" && ! -f "$INIT_CKPT" ]]; then
    if [[ -f "$PROJECT_DIR/checkpoints/stage2_smoke_s2b_cs433/best_combo.pt" ]]; then
        INIT_CKPT="$PROJECT_DIR/checkpoints/stage2_smoke_s2b_cs433/best_combo.pt"
    else
        INIT_CKPT="dns"
    fi
fi

if [[ "$EXP_MODE" == "s3a" ]]; then
    VC_MODE="blind"
    TAG="stage3_s3a_blind_film_cs433"
    [[ "$SMOKE" == "1" ]] && TAG="stage3_smoke_s3a_cs433"
else
    VC_MODE="unified"
    TAG="stage3_s3b_enroll_film_cs433"
    [[ "$SMOKE" == "1" ]] && TAG="stage3_smoke_s3b_cs433"
fi

CKPT_DIR="$PROJECT_DIR/checkpoints/${TAG}"
ENH_BASE="$PROJECT_DIR/outputs/${TAG}"

echo "=================================================================="
echo "[stage3-cs433] TAG=$TAG | mode=$VC_MODE | init=$INIT_CKPT | SMOKE=$SMOKE | seed=$SEED"
echo "=================================================================="

python -u scripts/train_stage3.py \
    --init_ckpt "$INIT_CKPT" \
    --manifest "$MANIFEST" \
    --out_dir "$CKPT_DIR" \
    --mode "$VC_MODE" \
    --epochs "$EPOCHS" \
    --freeze_backbone_epochs "$FREEZE_BB" \
    --batch_size "$BS" \
    --grad_accum "$GRAD_ACCUM" \
    --grad_checkpoint "$GRAD_CKPT" \
    --bf16 "$BF16" \
    --backbone_lr "$BB_LR" \
    --cond_lr "$COND_LR" \
    --p_drop_enroll "$P_DROP_ENROLL" \
    --use_metricgan 1 \
    --eval_every "$EVAL_EVERY" \
    --patience "$PATIENCE" \
    --pesq_jobs 4 \
    --preload 1 \
    --seed "$SEED" \
    --smoke "$SMOKE"

BEST_CKPT="$CKPT_DIR/best_combo.pt"

eval_one_mode() {
    local DS="$1"
    local ENROLL_MODE="$2"
    local ENH_DIR="${ENH_BASE}/${DS}_tt_${ENROLL_MODE}"
    local SYS_NAME="${TAG}_${ENROLL_MODE}"

    if [[ "$SMOKE" == "1" ]]; then
        local SMOKE_RES="$PROJECT_DIR/results/cs433_official_smoke"
        local SMOKE_MANIFEST="${SMOKE_RES}/${SYS_NAME}_${DS}_smoke_manifest.csv"
        mkdir -p "$SMOKE_RES"

        if [[ "$DS" == "pvqd" ]]; then
            python -u scripts/infer_stage3.py \
                --ckpt "$BEST_CKPT" \
                --manifest "$MANIFEST" \
                --split tt \
                --enroll_mode "$ENROLL_MODE" \
                --enhanced_dir "$ENH_DIR" \
                --max_files 10 \
                --write_smoke_manifest "$SMOKE_MANIFEST" \
                --seed "$SEED" \
                --device cuda
        else
            python -u scripts/infer_stage3.py \
                --ckpt "$BEST_CKPT" \
                --dataset "$DS" \
                --split tt \
                --enroll_mode "$ENROLL_MODE" \
                --enhanced_dir "$ENH_DIR" \
                --max_files 10 \
                --write_smoke_manifest "$SMOKE_MANIFEST" \
                --seed "$SEED" \
                --device cuda
        fi

        PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
            --dataset "$DS" \
            --system "${SYS_NAME}_smoke" \
            --enhanced_dir "$ENH_DIR" \
            --manifest_override "$SMOKE_MANIFEST" \
            --out_dir "$SMOKE_RES" \
            --workers 4
    else
        if [[ "$DS" == "pvqd" ]]; then
            python -u scripts/infer_stage3.py \
                --ckpt "$BEST_CKPT" \
                --manifest "$MANIFEST" \
                --split tt \
                --enroll_mode "$ENROLL_MODE" \
                --enhanced_dir "$ENH_DIR" \
                --max_files 0 \
                --seed "$SEED" \
                --device cuda
        else
            python -u scripts/infer_stage3.py \
                --ckpt "$BEST_CKPT" \
                --dataset "$DS" \
                --split tt \
                --enroll_mode "$ENROLL_MODE" \
                --enhanced_dir "$ENH_DIR" \
                --max_files 0 \
                --seed "$SEED" \
                --device cuda
        fi

        PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
            --dataset "$DS" \
            --system "$SYS_NAME" \
            --enhanced_dir "$ENH_DIR" \
            --out_dir "$OUT_RES" \
            --workers 4
    fi
}

if [[ "$VC_MODE" == "blind" ]]; then
    eval_one_mode pvqd blind
    if [[ "$SMOKE" != "1" && "$EVAL_ALL_DOMAINS" == "1" ]]; then
        eval_one_mode libri blind
        eval_one_mode vbd blind
    fi
else
    # Unified Stage 3B: evaluate matched, blind, and mismatched causal ablation on CS433 PVQD test
    eval_one_mode pvqd matched
    eval_one_mode pvqd blind
    eval_one_mode pvqd mismatched
    if [[ "$SMOKE" != "1" && "$EVAL_ALL_DOMAINS" == "1" ]]; then
        eval_one_mode libri matched
        eval_one_mode libri blind
        eval_one_mode vbd matched
        eval_one_mode vbd blind
    fi
fi

if [[ "$SMOKE" != "1" ]]; then
    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --summarize_all \
        --out_dir "$OUT_RES" \
        --workers 4
    echo ""
    cat "$OUT_RES/summary_report.md"
fi

echo "[stage3-cs433] DONE!"
