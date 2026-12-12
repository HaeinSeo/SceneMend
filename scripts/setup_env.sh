#!/usr/bin/env bash
# SceneMend environment setup script (targets WSL2 Ubuntu 24.04 + CUDA 12.8 + RTX 50 series).
# Prerequisites: miniconda, uv (optional), /usr/local/cuda-12.8 (nvcc; for gsplat JIT compilation)
set -e
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda env list | grep -q "^scenemend " || conda create -y -n scenemend python=3.11
conda activate scenemend
PIP="pip install"
command -v uv >/dev/null 2>&1 && PIP="uv pip install"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"

# RTX 50 series (sm_120) requires PyTorch 2.7+ built with CUDA 12.8.
$PIP torch torchvision --index-url https://download.pytorch.org/whl/cu128
$PIP -r "$(dirname "${BASH_SOURCE[0]}")/../requirements.txt"
# Official VGGT code (package name vggt). The facebook/VGGT-1B weights are downloaded from HF on first run.
$PIP "git+https://github.com/facebookresearch/vggt.git"
python -c "import torch, gsplat; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gsplat', gsplat.__version__)"
