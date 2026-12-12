#!/bin/bash

#SBATCH --job-name=cs433-eval
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/cs433-eval-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

EVAL_PYTHON="${EVAL_PYTHON:-.venv_eval/bin/python}"
test -x "$EVAL_PYTHON" || { echo "missing $EVAL_PYTHON"; exit 1; }

SKIP_ARG=""
if [ "${SKIP_EXISTING:-0}" = "1" ]; then
    SKIP_ARG="--skip_existing"
fi

echo "[cs433-eval] Running official 4-metric + Balanced-16 evaluation via $EVAL_PYTHON"
"$EVAL_PYTHON" -u scripts/eval_cs433_official.py \
    --pvqd_manifest datasets/pvqd_manifest_cs433.csv \
    --libri_manifest datasets/libri_chime3_manifest.csv \
    --vbd_manifest datasets/vbd_manifest.csv \
    --gate_dir checkpoints/cs433_exp06_domain_gate \
    --out_dir results/cs433_official_metrics \
    --workers "${WORKERS:-4}" \
    $SKIP_ARG

echo "[cs433-eval] Summary report:"
cat results/cs433_official_metrics/summary_report.md
