#!/usr/bin/env bash
# Prepare a vast.ai instance (a container started from the pinned base image below) for the
# GPU stages. Runs ON the instance from /workspace/08-agentic-rl-small-model, with Kaavali
# (Project 4) copied next to it as /workspace/04-kaavali (this project's path dependency):
#
#   bash gpu/setup.sh
#
# Base image: pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel (the image ART's own GPU Dockerfile
# starts from). Needs a driver for CUDA 13 (vast.ai offer filter cuda_vers>=13.0), because the
# serving venv uses vLLM 0.33.0, Project 1's pin, whose wheels are CUDA 13 only.
#
# Three venvs, so the pinned stacks never fight:
#   .venv              this project (uv.lock): CLI, evaluation, import
#   gpu/.venv-train    this project + openpipe-art[backend] 0.5.23 (Unsloth, TRL, PEFT, torch)
#   gpu/.venv-vllm     vLLM 0.33.0 for serving the trained model and the judge
# Safe to run again. It never reads a Hugging Face token or an API key.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_VERSION="0.13.6"
ART_SPEC="openpipe-art[backend]==0.5.23"
VLLM_SPEC="vllm==0.33.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
UV="$HOME/.local/bin/uv"

say() { printf '\n==> %s\n' "$*"; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

cd "$REPO"
[[ -d ../04-kaavali ]] || die "copy Kaavali (04-kaavali) next to this folder first"

say "GPU"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: run this on the GPU instance"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

say "uv $UV_VERSION"
if [[ ! -x "$UV" ]]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" |
    env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
fi
"$UV" --version

say "Project venv (.venv)"
"$UV" sync --locked --no-dev --managed-python

say "Training venv (gpu/.venv-train): $ART_SPEC"
[[ -x gpu/.venv-train/bin/python ]] || "$UV" venv --managed-python --python 3.12 gpu/.venv-train
"$UV" pip install --python gpu/.venv-train/bin/python --extra-index-url "$TORCH_INDEX" \
  --index-strategy unsafe-best-match -e ../04-kaavali -e . "$ART_SPEC"

say "Serving venv (gpu/.venv-vllm): $VLLM_SPEC"
[[ -x gpu/.venv-vllm/bin/python ]] || "$UV" venv --managed-python --python 3.12 gpu/.venv-vllm
"$UV" pip install --python gpu/.venv-vllm/bin/python "$VLLM_SPEC"

say "Versions (gpu/results/host.txt)"
mkdir -p gpu/results
{
  date -u +%FT%TZ
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  gpu/.venv-train/bin/python -c 'import importlib.metadata as m
for d in ("openpipe-art", "unsloth", "trl", "peft", "transformers", "torch"):
    print(d, m.version(d))'
  gpu/.venv-vllm/bin/python -c 'import vllm; print("vllm", vllm.__version__)'
  git rev-parse HEAD 2>/dev/null || echo "commit: (copied with git archive)"
} | tee gpu/results/host.txt
echo
echo "Done. Next: bash gpu/stage.sh smoke"
