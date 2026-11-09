#!/usr/bin/env bash
# Build the training environment on a fresh EzyCloudX GPU container (spec §8.1).
#
#   bash scripts/setup_gpu.sh && source /root/venv/bin/activate
#
# Uses a separate venv: the image's own conda environment is too old (torch 2.2.1, pip 23,
# old brotli/zstandard, mismatched torchvision) and broke when upgraded in place.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-/root/venv}"
PYTHON="${PYTHON:-python}"
TORCH_VERSION="2.14.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu126"

py_version="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$py_version" != "3.10" ]]; then
  echo "warning: $PYTHON is Python $py_version; spec §8 fixes Python 3.10" >&2
fi

if ! command -v tmux >/dev/null; then
  apt-get update -qq && apt-get install -y -qq tmux
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q -U pip
"$VENV/bin/pip" install -q "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
"$VENV/bin/pip" install -q -r "$ROOT/requirements.txt"

cd "$ROOT"
"$VENV/bin/python" scripts/check_env.py

mkdir -p reports logs  # logs/ is git-ignored, so a fresh clone doesn't have it
{
  echo "date        $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit      $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "gpu         $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
  echo "python      $("$VENV/bin/python" --version 2>&1)"
  "$VENV/bin/python" -c 'import torch, transformers; print(f"torch       {torch.__version__} (CUDA {torch.version.cuda})"); print(f"transformers {transformers.__version__}")'
  echo
  "$VENV/bin/pip" freeze
} > reports/env.txt
echo "wrote reports/env.txt"
