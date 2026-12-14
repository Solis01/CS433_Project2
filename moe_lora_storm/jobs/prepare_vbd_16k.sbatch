#!/bin/bash

#SBATCH --job-name=prep-vbd16k
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/prepare-vbd16k-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "[prep-vbd16k] host=$(hostname)  date=$(date)"
echo "[prep-vbd16k] EXTRA_ARGS=${EXTRA_ARGS:-<none>}"

# Compute nodes do not have `uv` installed; use the tiny isolated venv created on the login node
# under datasets/vbd_raw/.venv_prep (completely separate from .venv and gitignored).
PREP_PYTHON="${PREP_PYTHON:-datasets/vbd_raw/.venv_prep/bin/python}"
if [ ! -x "$PREP_PYTHON" ]; then
    echo "[error] Missing $PREP_PYTHON. Create it on the login node first:"
    echo "        uv venv datasets/vbd_raw/.venv_prep && uv pip install --python datasets/vbd_raw/.venv_prep/bin/python pyarrow soundfile scipy"
    exit 1
fi

"$PREP_PYTHON" -u scripts/prepare_vbd_16k.py \
    --hf_dir "${HF_DIR:-datasets/vbd_raw/hf_16k/data}" \
    --log_dir "${LOG_DIR:-datasets/vbd_raw/logfiles}" \
    --out_dir "${OUT_DIR:-datasets/vbd_16k}" \
    --manifest "${MANIFEST:-datasets/vbd_manifest.csv}" \
    --val_speakers "${VAL_SPEAKERS:-p226,p287}" \
    --workers "${WORKERS:-4}" \
    ${EXTRA_ARGS:-}

echo "[prep-vbd16k] done:"
ls -lh "${MANIFEST:-datasets/vbd_manifest.csv}"
du -sh "${OUT_DIR:-datasets/vbd_16k}"
