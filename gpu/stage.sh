#!/usr/bin/env bash
# One command per GPU stage. Runs ON the instance after gpu/setup.sh, from the repo root:
#
#   bash gpu/stage.sh smoke                  5 SFT steps + 2 tiny GRPO steps (results/smoke/)
#   bash gpu/stage.sh sft                    SFT for format -> gpu/results/sft/merged
#   bash gpu/stage.sh judge                  judge model on 127.0.0.1:8102 (background vLLM)
#   bash gpu/stage.sh grpo verifiable|judge|mix
#   bash gpu/stage.sh serve RUN_ID           trained LoRA on 127.0.0.1:8000 (background vLLM)
#   bash gpu/stage.sh serve-base             the untrained base model on 127.0.0.1:8000
#   bash gpu/stage.sh eval MODEL ROLE        e.g. eval bank-mix policy, eval base baseline
#   bash gpu/stage.sh stop                   stop the vLLM servers this script started
#   bash gpu/stage.sh all                    everything above in order, on one instance
#
# Real model calls count against ARL_HARD_LIMIT (default 0) in gpu/results/llm_ledger.json:
# judge calls during GRPO (`arl grpo-plan` prints how many) and every evaluation call. Set it
# to the count the owner agreed. `eval` also needs ARL_GPU_USD_PER_HOUR, the instance's real
# dph, for cost per resolved ticket.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
RESULTS="gpu/results"
LOGS="$RESULTS/logs"
VLLM="gpu/.venv-vllm/bin/vllm"
TRAIN_ARL="gpu/.venv-train/bin/arl"
ARL=".venv/bin/arl"
# Project 1's vLLM serving flags (01-telugu-token-cost/src/app/core/engines/vllm.py), plus
# the tool-call parser Qwen3 needs.
SERVE_FLAGS=(--host 127.0.0.1 --tensor-parallel-size 1 --max-model-len 16384
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes)

export ARL_DATA_DIR="$RESULTS"
export ARL_DATABASE_URL="sqlite:///$RESULTS/arl.db"
export ARL_LEDGER_PATH="$RESULTS/llm_ledger.json"
export ARL_JUDGE_BASE_URL="${ARL_JUDGE_BASE_URL:-http://127.0.0.1:8102/v1}"
export ARL_JUDGE_MODEL="${ARL_JUDGE_MODEL:-judge}"

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

wait_ready() { # port, log
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0
    sleep 5
  done
  die "server on :$1 did not come up; see $2"
}

start_vllm() { # name, port, model, extra flags...
  local name="$1" port="$2" model="$3"
  shift 3
  mkdir -p "$LOGS"
  nohup "$VLLM" serve "$model" --port "$port" "$@" >"$LOGS/$name.log" 2>&1 &
  echo $! >"$LOGS/$name.pid"
  wait_ready "$port" "$LOGS/$name.log"
  echo "$name up on 127.0.0.1:$port (pid $(cat "$LOGS/$name.pid"))"
}

latest_checkpoint() { # run id
  find "$RESULTS/runs/$1/art" -type d -path '*/checkpoints/*' 2>/dev/null | sort | tail -n 1
}

stage="${1:-}"
case "$stage" in
  smoke)
    export ARL_DATA_DIR="$RESULTS/smoke"
    "$ARL" sft-data --out "$ARL_DATA_DIR/sft/train.jsonl"
    "$TRAIN_ARL" train-sft --base-model "$BASE_MODEL" --data "$ARL_DATA_DIR/sft/train.jsonl" \
      --out "$ARL_DATA_DIR/sft" --max-steps 5
    "$TRAIN_ARL" train-grpo --reward verifiable --judge fake --base-model "$ARL_DATA_DIR/sft/merged" \
      --steps 2 --tasks-per-step 2 --group-size 2
    ;;
  sft)
    "$ARL" sft-data --out "$RESULTS/sft/train.jsonl"
    "$TRAIN_ARL" train-sft --base-model "$BASE_MODEL" --data "$RESULTS/sft/train.jsonl" \
      --out "$RESULTS/sft"
    ;;
  judge)
    start_vllm judge 8102 "$JUDGE_MODEL" "${SERVE_FLAGS[@]}" --served-model-name judge \
      --gpu-memory-utilization 0.25
    ;;
  grpo)
    reward="${2:-}"
    [[ "$reward" =~ ^(verifiable|judge|mix)$ ]] || die "usage: stage.sh grpo verifiable|judge|mix"
    [[ -d "$RESULTS/sft/merged" ]] || die "run the sft stage first"
    "$ARL" grpo-plan --reward "$reward"
    "$TRAIN_ARL" train-grpo --reward "$reward" --base-model "$RESULTS/sft/merged"
    ;;
  serve)
    run="${2:-}"
    [[ -n "$run" ]] || die "usage: stage.sh serve RUN_ID (a folder under $RESULTS/runs)"
    ckpt="$(latest_checkpoint "$run")"
    [[ -n "$ckpt" ]] || die "no LoRA checkpoint under $RESULTS/runs/$run/art"
    reward="${run#grpo-}"
    reward="${reward%%-*}"
    start_vllm policy 8000 "$RESULTS/sft/merged" "${SERVE_FLAGS[@]}" --served-model-name sft \
      --enable-lora --lora-modules "bank-$reward=$ckpt" --max-lora-rank 64 \
      --gpu-memory-utilization 0.6
    echo "served: sft (SFT only) and bank-$reward (SFT + GRPO) from $ckpt"
    ;;
  serve-base)
    start_vllm policy 8000 "$BASE_MODEL" "${SERVE_FLAGS[@]}" --served-model-name base \
      --gpu-memory-utilization 0.6
    ;;
  eval)
    model="${2:-}"
    role="${3:-policy}"
    [[ -n "$model" ]] || die "usage: stage.sh eval MODEL [policy|baseline]"
    [[ -n "${ARL_GPU_USD_PER_HOUR:-}" ]] || die "set ARL_GPU_USD_PER_HOUR to the instance's real dph"
    ARL_POLICY_BASE_URL=http://127.0.0.1:8000/v1 ARL_POLICY_MODEL="$model" \
      "$ARL" eval --agent policy --role "$role" --trials 4
    ;;
  stop)
    for name in policy judge; do
      pid_file="$LOGS/$name.pid"
      [[ -f "$pid_file" ]] && kill "$(cat "$pid_file")" 2>/dev/null && echo "stopped $name"
      rm -f "$pid_file"
    done
    ;;
  all)
    bash "$0" sft
    bash "$0" judge
    for reward in verifiable judge mix; do bash "$0" grpo "$reward"; done
    bash "$0" stop
    bash "$0" serve-base
    bash "$0" eval base baseline
    bash "$0" stop
    first=1
    for reward in verifiable judge mix; do
      run="$(basename "$(find "$RESULTS/runs" -maxdepth 1 -name "grpo-$reward-*" | sort | tail -n 1)")"
      bash "$0" serve "$run"
      if [[ $first == 1 ]]; then
        bash "$0" eval sft baseline
        first=0
      fi
      bash "$0" eval "bank-$reward" policy
      bash "$0" stop
    done
    ;;
  *)
    sed -n '2,18p' "$0"
    exit 2
    ;;
esac
