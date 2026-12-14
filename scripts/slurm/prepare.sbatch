#!/bin/bash
#SBATCH --job-name=p2-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00

set -euo pipefail
umask 077
: "${P2_CODE_DIR:?Set P2_CODE_DIR to the synchronized P2 source directory}"
exec "${P2_PREPARE_PYTHON:-python3}" "$P2_CODE_DIR/scripts/data/prepare_training_data.py" "$@"
