#!/bin/bash

#SBATCH --job-name=s0-cs433-zs
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/stage0-cs433-%j.log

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
MAX_FILES=0
if [[ "$SMOKE" == "1" ]]; then
    MAX_FILES=10
    OUT_RES="$PROJECT_DIR/results/cs433_official_smoke"
    mkdir -p "$OUT_RES"
fi

echo "=================================================================="
echo "[stage0-cs433] Zero-shot MP-SENet on CS433_Project2 test | SMOKE=$SMOKE"
echo "=================================================================="

# 1. Evaluate B0_noisy baseline on CS433 PVQD test (sanity-checked vs teammate E0 noisy_*)
if [[ "$SMOKE" != "1" ]]; then
    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --dataset pvqd \
        --system B0_noisy \
        --is_noisy_baseline \
        --out_dir "$OUT_RES" \
        --workers 4
fi

# 2. Zero-shot inference + official 4-metric eval for g_best_dns and g_best_vb
for ckpt in dns vb; do
    if [[ "$SMOKE" == "1" ]]; then
        ENH_DIR="$PROJECT_DIR/outputs/cs433_stage0_smoke/${ckpt}/pvqd_tt"
        SMOKE_MANIFEST="${OUT_RES}/smoke_manifest_${ckpt}.csv"
        python -u scripts/infer_mpsenet.py \
            --ckpt "$ckpt" \
            --manifest "$MANIFEST" \
            --split tt \
            --enhanced_dir "$ENH_DIR" \
            --max_files "$MAX_FILES" \
            --write_smoke_manifest "$SMOKE_MANIFEST" \
            --device cuda

        PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
            --dataset pvqd \
            --system "stage0_zeroshot_${ckpt}_cs433_smoke" \
            --enhanced_dir "$ENH_DIR" \
            --manifest_override "$SMOKE_MANIFEST" \
            --out_dir "$OUT_RES" \
            --workers 4
    else
        ENH_DIR="$PROJECT_DIR/outputs/cs433_stage0_zeroshot/${ckpt}/pvqd_tt"
        python -u scripts/infer_mpsenet.py \
            --ckpt "$ckpt" \
            --manifest "$MANIFEST" \
            --split tt \
            --enhanced_dir "$ENH_DIR" \
            --max_files 0 \
            --device cuda

        PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
            --dataset pvqd \
            --system "stage0_zeroshot_${ckpt}_cs433" \
            --enhanced_dir "$ENH_DIR" \
            --out_dir "$OUT_RES" \
            --workers 4
    fi
done

# 3. Generate unified CS433 summary comparing Stage 0 vs teammate E0/E1/E2/E2b/C1/A1
if [[ "$SMOKE" != "1" ]]; then
    PYTHONPATH="" "$EVAL_PY" -u scripts/eval_cs433_official.py \
        --summarize_all \
        --out_dir "$OUT_RES" \
        --workers 4
    echo ""
    cat "$OUT_RES/summary_report.md"
fi

echo "[stage0-cs433] DONE!"
