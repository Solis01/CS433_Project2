#!/bin/bash
#SBATCH --job-name=p2-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00

set -euo pipefail
umask 077
: "${P2_CODE_DIR:?Set P2_CODE_DIR to the synchronized P2 source directory}"
: "${P2_PYTHON:?Set P2_PYTHON to the absolute path to the Kuma environment Python}"
export STORM_NATIVE_OPS=1 WANDB_MODE=disabled WANDB_ERROR_REPORTING=false
exec "$P2_PYTHON" "$P2_CODE_DIR/scripts/train.py" "$@"
