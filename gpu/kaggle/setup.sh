#!/usr/bin/env bash
# Prepare a Kaggle GPU session (2x T4 16 GB, fp16 only) for the stages in gpu/kaggle/stage.sh.
# Runs from this repo, with Kaavali (04-kaavali), runlog (00-runlog) and vastgpu (00-vastgpu)
# next to it, as the path dependencies in uv.lock expect:
#
#   bash gpu/kaggle/setup.sh            add JUDGE=1 in week 2 for the judge's vLLM
#   CPU_CHECK=1 JUDGE=1 bash gpu/kaggle/setup.sh   a CPU session for `stage.sh cpucheck`: the
#                                       same venvs; no GPU expected, Unsloth not imported
#
# Kaggle's image has Python 3.13; ART's stack needs 3.12, so everything runs in uv-managed
# Python 3.12 venvs under $ARL_VENVS (default /tmp/arl-venvs: not saved with the output, so
# each session installs again). Safe to run again. It never reads a token or an API key.
set -euo pipefail
# Kaggle sets UV_SYSTEM_PYTHON, which sends `uv pip install` into the image's Python 3.13 and
# leaves a uv venv empty (P3 hit this, 2026-11-03). Everything here goes into the Python 3.12
# venvs below, always with an explicit --python, so it is switched off.
unset UV_SYSTEM_PYTHON

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UV_VERSION="0.13.6"
ART_SPEC="openpipe-art[backend]==0.5.23"
JUDGE_VLLM_SPEC="${JUDGE_VLLM_SPEC:-vllm==0.25.1}" # ART's own vLLM version, which supports T4
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
VENVS="${ARL_VENVS:-/tmp/arl-venvs}"
UV="$HOME/.local/bin/uv"
# ART 0.5.23 keeps vLLM out of the training venv: it builds its own pinned vLLM runtime with
# `uv sync` on first use, choosing CUDA 12 or 13 from nvidia-smi. Kaggle's T4 driver reports
# CUDA 13, so the profile is pinned to cuda13 here, in stage.sh and in the CPU check alike.
export ART_VLLM_RUNTIME_CUDA_PROFILE="${ART_VLLM_RUNTIME_CUDA_PROFILE:-cuda13}"
export ART_VLLM_RUNTIME_CACHE_DIR="${ART_VLLM_RUNTIME_CACHE_DIR:-/tmp/art-cache/vllm_runtime}"

say() { printf '\n==> %s\n' "$*"; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

# The session clock starts here: stage.sh reads this, so setup time counts toward the limit.
[[ -f /tmp/arl-session-start ]] || date +%s >/tmp/arl-session-start

cd "$REPO"
for sibling in ../04-kaavali ../00-runlog ../00-vastgpu; do
  [[ -d "$sibling" ]] || die "copy $(basename "$sibling") next to this folder first"
done

say "GPUs"
if [[ "${CPU_CHECK:-0}" == 1 ]]; then
  echo "CPU check: no GPU expected"
else
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: run this in a Kaggle GPU session"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
fi

say "uv $UV_VERSION"
if [[ ! -x "$UV" ]]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" |
    env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
fi

say "Project venv ($VENVS/project)"
UV_PROJECT_ENVIRONMENT="$VENVS/project" "$UV" sync --locked --no-dev --managed-python

say "Training venv ($VENVS/train): $ART_SPEC"
[[ -x "$VENVS/train/bin/python" ]] || "$UV" venv --managed-python --python 3.12 "$VENVS/train"
"$UV" pip install --python "$VENVS/train/bin/python" --extra-index-url "$TORCH_INDEX" \
  --index-strategy unsafe-best-match -e ../04-kaavali -e ../00-runlog -e . "$ART_SPEC" pytest

if [[ "${JUDGE:-0}" == 1 ]]; then
  say "Judge venv ($VENVS/vllm): $JUDGE_VLLM_SPEC"
  [[ -x "$VENVS/vllm/bin/python" ]] || "$UV" venv --managed-python --python 3.12 "$VENVS/vllm"
  "$UV" pip install --python "$VENVS/vllm/bin/python" "$JUDGE_VLLM_SPEC"
fi

say "Check the venvs are the ones that got the packages"
"$VENVS/project/bin/python" -c 'import app, kaavali, runlog' ||
  die "the project venv is empty: packages went elsewhere"
if [[ "${CPU_CHECK:-0}" == 1 ]]; then # Unsloth refuses to import without a GPU
  "$VENVS/train/bin/python" -c 'import app, trl, peft, transformers' ||
    die "the training venv is empty: packages went elsewhere"
else
  "$VENVS/train/bin/python" -c 'import art, unsloth, app' ||
    die "the training venv is empty: packages went elsewhere"
fi
if [[ "${JUDGE:-0}" == 1 ]]; then
  "$VENVS/vllm/bin/python" -c 'import vllm' || die "the judge venv is empty: packages went elsewhere"
fi

say "ART's vLLM runtime ($ART_VLLM_RUNTIME_CUDA_PROFILE, $ART_VLLM_RUNTIME_CACHE_DIR)"
# Built here so setup pays for it, not the first GRPO step; ART finds it again by its hash.
runtime_python="$(PATH="$(dirname "$UV"):$PATH" "$VENVS/train/bin/python" -c '
import sys, time
from pathlib import Path
from art.vllm_runtime import ensure_vllm_runtime
t0 = time.time()
binary = ensure_vllm_runtime(progress=lambda message: print(message, file=sys.stderr))
print(f"ART vLLM runtime ready in {time.time() - t0:.0f} s", file=sys.stderr)
print(Path(binary).parent / "python")')"
echo "$runtime_python" >/tmp/arl-art-runtime-python
# flashinfer must bind the real libcudart before ART's plugin loads tilelang's stub (ninth smoke).
"$VENVS/project/bin/arl" art-runtime-hook --python "$runtime_python"
"$runtime_python" -c 'import importlib.metadata as m, torch
flags = torch._C._cuda_getArchFlags()
print("ART runtime: vllm", m.version("vllm"), "torch", torch.__version__, "CUDA archs", flags)
assert "sm_75" in flags, "this runtime has no T4 (sm_75) kernels"'

say "Versions"
"$VENVS/train/bin/python" -c 'import importlib.metadata as m, torch
for d in ("openpipe-art", "unsloth", "trl", "peft", "transformers", "torch", "bitsandbytes"):
    print(d, m.version(d))
print("bf16 supported:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())'
if [[ "${JUDGE:-0}" == 1 ]]; then
  "$VENVS/vllm/bin/python" -c 'import importlib.metadata as m; print("judge vllm", m.version("vllm"))'
fi
echo
echo "Done. Next: bash gpu/kaggle/stage.sh smoke (or cpucheck in a CPU session)"
