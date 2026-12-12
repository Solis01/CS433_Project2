#!/bin/bash

#SBATCH --job-name=storm-build
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=storm-build-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

# Load EPFL modules
module load gcc/13.2.0
module load cuda/12.4.1

# Activate Python environment
source .venv/bin/activate

# CUDA compilation settings
export MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST="8.9;9.0"
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions_cu124"
export WANDB_MODE=disabled

mkdir -p "$TORCH_EXTENSIONS_DIR"

# Check allocated resources
echo "===== GPU ====="
hostname
nvidia-smi

# Check environment
echo "===== Environment ====="
python --version
nvcc --version
echo "CUDA_HOME: $CUDA_HOME"

# Test PyTorch CUDA
echo "===== PyTorch CUDA test ====="

python -u - <<'PY'
import torch
import torchaudio
import pytorch_lightning
import pesq
import soundfile

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Lightning:", pytorch_lightning.__version__)

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))
print("VRAM:", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GiB")

x = torch.randn(1024, 1024, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("CUDA computation OK")
PY

# Compile and import StoRM
echo "===== StoRM compilation ====="

python -u -c "from sgmse.model import StochasticRegenerationModel; print('StoRM model OK')"

echo "===== ALL TESTS PASSED ====="
