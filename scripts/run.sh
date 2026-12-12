#!/usr/bin/env bash
# WSL run wrapper: activates the conda env, sets CUDA paths, then runs the command from the repo root.
# Usage:  bash scripts/run.sh python scripts/00_check_env.py
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${SCENEMEND_ENV:-scenemend}"
# gsplat JIT-compiles its CUDA kernels on first run, so nvcc is required.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$REPO:$PYTHONPATH"
export PYTHONUNBUFFERED=1
cd "$REPO"
exec "$@"
