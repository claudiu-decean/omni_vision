#!/usr/bin/env bash
# Set up and run the PoC on a Linux machine with an NVIDIA GPU.
#   HF_TOKEN=... scripts/cloud_gpu_run.sh [Hydra overrides]
# Checks everything first, so a missing prerequisite fails before anything is installed.
# Steps and troubleshooting: docs/runbooks/cloud-gpu.md
set -euo pipefail
cd "$(dirname "$0")/.."

MIN_DRIVER=580  # NVIDIA's minimum for CUDA 13.x applications
data="${NUSCENES_ROOT:-data/nuscenes}"
problems=()

if ! command -v uv >/dev/null; then
  problems+=("uv is missing: https://docs.astral.sh/uv/getting-started/installation/")
fi
if ! command -v nvidia-smi >/dev/null; then
  problems+=("nvidia-smi is missing: install the NVIDIA driver, version $MIN_DRIVER or newer")
else
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
  if ((${driver%%.*} < MIN_DRIVER)); then
    problems+=("NVIDIA driver $driver is too old: CUDA 13 needs $MIN_DRIVER or newer")
  fi
fi
if [[ -z "${HF_TOKEN:-}" && "$*" != *"~teachers.dinov3"* ]]; then
  problems+=("HF_TOKEN is not set: DINOv3 needs it (or pass: ~teachers.dinov3 ~tasks.distill_dinov3)")
fi
if [[ ! -f "$data/v1.0-mini/scene.json" ]]; then
  problems+=("nuScenes-mini is not in $data: run scripts/download_nuscenes_mini.sh")
fi
if ((${#problems[@]})); then
  printf 'Not ready:\n' >&2
  printf '  - %s\n' "${problems[@]}" >&2
  exit 1
fi

export TORCH=cu132
make setup
UV_NO_SYNC=1 uv run python -c 'import torch; assert torch.cuda.is_available(), "torch cannot see the GPU"'
make train-poc ARGS="trainer=cuda $*"
