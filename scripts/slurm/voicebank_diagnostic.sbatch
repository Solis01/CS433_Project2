#!/bin/bash
#SBATCH --job-name=p2-vb-diagnostic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail
umask 077
: "${P2_CODE_DIR:?Set P2_CODE_DIR to the synchronized P2 source directory}"
: "${P2_PYTHON:?Set P2_PYTHON to the Kuma environment Python}"
: "${VB_RUN:?Set VB_RUN to the diagnostic scratch directory}"
: "${VB_E0:?Set VB_E0 to the pretrained checkpoint}"
: "${VB_E1:?Set VB_E1 to the locked seed 433 checkpoint}"
: "${VB_E2:?Set VB_E2 to the locked seed 433 checkpoint}"
export STORM_NATIVE_OPS=1 WANDB_MODE=disabled WANDB_ERROR_REPORTING=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

data="$VB_RUN/dataset"
manifest="$data/voicebank_demand_test.csv"
if ! test -s "$manifest"; then
    "$P2_PYTHON" "$P2_CODE_DIR/scripts/data/prepare_voicebank_test.py" --archives "$VB_RUN/archives" --out-dir "$data"
fi

for model in e0 e1 e2; do
    case "$model" in
        e0) checkpoint=$VB_E0; weights=ema ;;
        e1) checkpoint=$VB_E1; weights=raw ;;
        e2) checkpoint=$VB_E2; weights=raw ;;
    esac
    "$P2_PYTHON" "$P2_CODE_DIR/scripts/evaluate.py" --data-dir "$data" --split test \
        --external-test-manifest "$manifest" --checkpoint "$checkpoint" --weights "$weights" \
        --out-dir "$VB_RUN/results-$SLURM_JOB_ID/$model"
done
