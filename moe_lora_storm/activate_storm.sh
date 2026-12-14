
#!/bin/bash

# Locate the project directory
STORM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# EPFL Kuma software modules
module load gcc/13.2.0
module load cuda/12.4.1
module load ffmpeg/6.1.1

# Activate Python virtual environment
source "$STORM_DIR/.venv/bin/activate"

# CUDA extension settings
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST="8.9;9.0"
export TORCH_EXTENSIONS_DIR="$STORM_DIR/.torch_extensions_cu124"

# Disable online experiment logging
export WANDB_MODE=disabled

echo "StoRM environment activated."

