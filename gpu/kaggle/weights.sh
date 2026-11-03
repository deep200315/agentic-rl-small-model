#!/usr/bin/env bash
# Kaggle CPU session (no GPU quota): download the approved weights once into this kernel's
# output, which the GPU stages mount through `kernel_sources` (GPU_PLAN.md rule 3).
#
#   bash gpu/kaggle/weights.sh         Qwen3-4B-Instruct-2507 (base) and Qwen3-8B-AWQ (judge)
#
# The weights go straight to /kaggle/working/weights (about 14 GB), not through vastgpu's
# results: run this stage with `vastgpu push` and `status` only, never `pull` or `run-all`,
# which would download the whole output to the Mac.
set -euo pipefail
unset UV_SYSTEM_PYTHON              # Kaggle sets it; uv's own tool env is used here
export HF_HUB_DISABLE_PROGRESS_BARS=1 # keep the kernel log readable

OUT="${WEIGHTS_OUT:-/kaggle/working/weights}"
[[ -d /kaggle/working ]] || {
  echo "error: run this in a Kaggle session" >&2
  exit 1
}
UV="$HOME/.local/bin/uv"
[[ -x "$UV" ]] || curl -LsSf "https://astral.sh/uv/0.13.6/install.sh" |
  env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
for model in Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-8B-AWQ; do
  dir="$OUT/$(basename "$model" | tr '[:upper:]' '[:lower:]')"
  [[ -f "$dir/config.json" ]] && continue
  "$UV" tool run --from 'huggingface_hub[cli]' hf download "$model" --local-dir "$dir"
done
du -sh "$OUT"/*
find "$OUT" -maxdepth 2 \( -name "*.safetensors" -o -name config.json \) -exec ls -l {} +
