#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ] || [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    echo "Usage: TORCH_CUDA_ARCH_LIST=8.6 $0 PATCHED_MOTIP_REPO WHEEL_OUTPUT_DIR" >&2
    exit 2
fi
precision_python="${PRECISION_PYTHON:-python}"
repo="$(realpath -- "$1")"
out="$(realpath -m -- "$2")"
"$precision_python" - <<'PY'
import torch
from pathlib import Path
from torch.utils.cpp_extension import CUDA_HOME

if not torch.cuda.is_available() or torch.version.cuda != "12.8":
    raise SystemExit("CUDA 12.8 PyTorch とビルド機の NVIDIA GPU が必要です")
if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
    raise SystemExit("CUDA 12.8 Toolkit の nvcc と CUDA_HOME が必要です")
print(torch.__version__, CUDA_HOME, torch.cuda.get_device_name())
PY
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p -- "$out"
cp -a -- "$repo/models/ops/." "$scratch/"
cd "$scratch"
"$precision_python" setup.py bdist_wheel --dist-dir "$out"
