#!/usr/bin/env bash
# Setup script for a rented Linux NVIDIA GPU pod (RunPod, Vast.ai, Lambda Labs).
# Usage: bash runners/runpod_setup.sh

set -euo pipefail

echo "=== GPU Check ==="
nvidia-smi

echo "=== Installing Python Dependencies ==="
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

echo "=== Checking PyTorch CUDA & nvcc ==="
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
which nvcc && nvcc --version || echo "WARNING: nvcc not found! Use a CUDA devel image."

echo ""
echo "Ready! Now run:"
echo "  python3 bench.py eval-cuda --model all"
echo "  python3 bench.py eval-rl --model all"
echo "  python3 bench.py leaderboard"
