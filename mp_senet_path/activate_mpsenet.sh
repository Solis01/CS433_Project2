#!/bin/bash

# Locate project root directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# EPFL Kuma compute-node software modules (safe when running on login node)
if command -v module >/dev/null 2>&1; then
    module load gcc/13.2.0
    module load cuda/12.4.1
    module load ffmpeg/6.1.1
fi

# Activate isolated Python 3.10 virtual environment (never call `uv` on compute nodes)
source "$PROJECT_DIR/.venv/bin/activate"

# CUDA & runtime settings for NVIDIA H100 MIG (22 GB)
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST="8.9;9.0"
export TORCH_EXTENSIONS_DIR="$PROJECT_DIR/.torch_extensions_cu124"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export WANDB_MODE=disabled
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"

echo "[mp_senet_path] Activated: $(which python) ($(python --version))"
