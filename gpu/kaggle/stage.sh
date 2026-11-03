#!/usr/bin/env bash
# Kaggle stages: 2x T4 16 GB (fp16, no bf16), 12 h sessions, 30 GPU-hours a week. Run in a GPU
# session from the repo root after gpu/kaggle/setup.sh (vastgpu's Kaggle backend does both):
#
#   bash gpu/kaggle/stage.sh smoke           ~20 min: GPU checks, 3 SFT steps and the merge, GRPO
#                                            1 step then resumed to 2, a 2-task eval
#   bash gpu/kaggle/stage.sh sft             SFT for format (4-bit LoRA, fp16); resumes
#   bash gpu/kaggle/stage.sh grpo REWARD     verifiable (week 1: rollouts on GPU 1) | judge | mix
#                                            (week 2: training on GPU 0, the judge on GPU 1); resumes
#   bash gpu/kaggle/stage.sh judge           week 2: the judge on GPU 1, in the background
#   bash gpu/kaggle/stage.sh eval REWARD [--baseline]
#                                            the run's newest checkpoint (or SFT only) via ART
#   bash gpu/kaggle/stage.sh week1           sft, grpo verifiable, evals: the same command in
#   bash gpu/kaggle/stage.sh week2           every session; finished steps are skipped
#   bash gpu/kaggle/stage.sh stop            stop the judge this script started
#
# Inputs found under /kaggle/input (mounted by vastgpu's datasets / kernel_sources):
# - weights/qwen3-4b-instruct-2507 and weights/qwen3-8b-awq (the `weights` stage's output);
#   without them the models come from Hugging Face (BASE_MODEL, JUDGE_MODEL override);
# - gpu/results-kaggle from an earlier session's output, restored to resume (RESUME_FROM
#   overrides).
# Model folders under /kaggle/input are copied to /tmp before anything loads them: read in place,
# the 4B base loaded at 7 s a tensor (36 min) in the first smoke, 2026-11-03.
# Saved output stays small: the SFT adapter, ART's newest LoRA checkpoints and the logs. The
# merged SFT model (8 GB) is rebuilt in /tmp each session. Every long step checkpoints at least
# every 30 min and stops itself before ARL_SESSION_STOP_HOURS (10.5) after setup began. Real
# calls (judge, evaluation) count against ARL_HARD_LIMIT in $RESULTS/llm_ledger.json.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

VENVS="${ARL_VENVS:-/tmp/arl-venvs}"
RESULTS="${ARL_RESULTS:-gpu/results-kaggle}"
MERGED="${ARL_MERGED:-/tmp/arl-merged}"
INPUT="${KAGGLE_INPUT:-/kaggle/input}"
LOCAL_WEIGHTS="${ARL_LOCAL_WEIGHTS:-/tmp/arl-weights}"
ARL="$VENVS/project/bin/arl"
TRAIN_ARL="$VENVS/train/bin/arl"
VLLM="$VENVS/vllm/bin/vllm"
PROFILE=(--profile kaggle-t4)

find_input() { # a directory under $INPUT whose path ends in $1 and holds $2
  [[ -d "$INPUT" ]] || return 0
  find "$INPUT" -maxdepth 8 -path "*/$1/$2" 2>/dev/null | head -n 1 | xargs -r dirname
}

BASE_MODEL="${BASE_MODEL:-$(find_input weights/qwen3-4b-instruct-2507 config.json)}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
JUDGE_MODEL="${JUDGE_MODEL:-$(find_input weights/qwen3-8b-awq config.json)}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-8B-AWQ}"
JUDGE_FLAGS="${JUDGE_FLAGS:---reasoning-parser qwen3 --default-chat-template-kwargs {\"enable_thinking\":false}}"
RESUME_FROM="${RESUME_FROM:-$(find_input gpu/results-kaggle llm_ledger.json)}"

started="$(cat /tmp/arl-session-start 2>/dev/null || date +%s)"
export ARL_SESSION_STARTED_AT="${ARL_SESSION_STARTED_AT:-$started}"
export ARL_DATA_DIR="$RESULTS"
export ARL_RUNS_DIR="$RESULTS/runlog"
export ARL_DATABASE_URL="sqlite:///$RESULTS/arl.db"
export ARL_LEDGER_PATH="$RESULTS/llm_ledger.json"
export ARL_JUDGE_BASE_URL="${ARL_JUDGE_BASE_URL:-http://127.0.0.1:8102/v1}"
export ARL_JUDGE_MODEL="${ARL_JUDGE_MODEL:-judge}"
export ACCELERATE_MIXED_PRECISION=fp16 # T4: no bf16
# Every job here is one process per GPU (no DDP), so no NCCL collective can hang; if one ever
# does, fail instead of waiting out the default 30 min. `bounded` below caps every step anyway.
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# Cost per resolved ticket: Kaggle hours are free, so evaluations are priced at a reference L4
# rate (owner's decision, 2026-11-03); results say "priced at a reference L4 rate; training ran
# on free Kaggle T4".
export ARL_GPU_USD_PER_HOUR="${ARL_GPU_USD_PER_HOUR:-0.42}"
export ARL_GPU_PRICE_SOURCE="${ARL_GPU_PRICE_SOURCE:-vast.ai on-demand median, L4, VASTAI.md live search 2026-11-03}"

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

preflight() { # under a minute, before anything heavy
  local t0=$SECONDS
  [[ "$(nvidia-smi -L | wc -l)" -ge 2 ]] || die "preflight: expected 2 GPUs, got $(nvidia-smi -L | wc -l)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  [[ -x "$ARL" && -x "$TRAIN_ARL" ]] || die "preflight: run gpu/kaggle/setup.sh first"
  if [[ -d "$BASE_MODEL" ]]; then
    compgen -G "$BASE_MODEL/*.safetensors" >/dev/null || die "preflight: no weights in $BASE_MODEL"
  else
    echo "preflight: $BASE_MODEL is not cached under $INPUT; it will download from Hugging Face"
  fi
  "$VENVS/train/bin/python" -c 'import torch; n = torch.cuda.device_count(); assert n >= 2, n; print("torch", torch.__version__, "GPUs", n, "bf16", torch.cuda.is_bf16_supported())'
  df -h /tmp /kaggle/working 2>/dev/null | tail -n +2 || true
  echo "preflight ok in $((SECONDS - t0)) s"
}

bounded() { # run a step, killed if it would outlive the session (a hang never eats the quota)
  local left
  left="$("$ARL" session-left)"
  ((left > 900)) || die "less than 15 min left in this session"
  timeout --signal=TERM --kill-after=120 "$((left - 600))s" "$@"
}

sample_memory() { # every 2 s, both GPUs, until the stage ends
  mkdir -p "$1"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -lms 2000 \
    >"$1/gpu-memory.csv" &
  echo $!
}

peak_memory() { # csv dir
  awk -F', ' '$2 > peak[$1] { peak[$1] = $2; total[$1] = $3 }
    END { for (g in peak) printf "GPU %s peak %d MiB of %d MiB\n", g, peak[g], total[g] }' \
    "$1/gpu-memory.csv" | sort | tee "$1/gpu-memory-peak.txt"
}

local_copy() { # model dir: copied from $INPUT to local disk once per session; prints the copy
  # Loading reads safetensors at random through mmap, which the /kaggle/input mount serves
  # slowly; one sequential copy per file (4 at a time) is read fast. Anything not under $INPUT
  # (a local folder, a Hugging Face id) is printed unchanged.
  local src="$1" dst t0 mib
  if [[ ! -d "$src" || "$src" != "$INPUT"/* ]]; then
    echo "$src"
    return 0
  fi
  dst="$LOCAL_WEIGHTS/$(basename "$src")"
  if [[ ! -e "$dst/.complete" ]]; then
    t0=$SECONDS
    rm -rf "$dst"
    (cd "$src" && find . -type d -exec mkdir -p "$dst/{}" \; &&
      find . -type f -print0 | xargs -0 -P 4 -I{} cp {} "$dst/{}") ||
      die "could not copy $src to $dst"
    touch "$dst/.complete"
    mib=$(($(du -sk "$dst" | cut -f1) / 1024))
    echo "copied $mib MiB from $src in $((SECONDS - t0)) s (about" \
      "$((mib / (SECONDS - t0 + 1))) MiB/s)" >&2
  fi
  echo "$dst"
}

restore() { # the previous session's output, once per session
  mkdir -p "$RESULTS"
  if [[ -n "$RESUME_FROM" && ! -e "$RESULTS/.restored" ]]; then
    cp -a "$RESUME_FROM/." "$RESULTS/"
    touch "$RESULTS/.restored"
    echo "restored $RESUME_FROM into $RESULTS"
  fi
}

enough_time() { # minutes needed before starting a step
  local left
  left="$("$ARL" session-left)"
  if ((left < $1 * 60)); then
    echo "about $((left / 60)) min left in this session: stopping; run the same stage again"
    return 1
  fi
}

finished() { # GRPO run folder whose notes say it finished
  grep -q '"notes": "finished' "$RESULTS/runs/grpo-$1/run.json" 2>/dev/null
}

sft() {
  [[ -f "$RESULTS/sft/adapter/adapter_config.json" ]] && return 0
  "$ARL" sft-data --out "$RESULTS/sft/train.jsonl"
  CUDA_VISIBLE_DEVICES=0 bounded "$TRAIN_ARL" train-sft "${PROFILE[@]}" --base-model "$BASE_MODEL" \
    --data "$RESULTS/sft/train.jsonl" --out "$RESULTS/sft" --merged-dir "$MERGED"
}

merged() { # the merged SFT model in /tmp, rebuilt from the saved adapter when missing
  [[ -f "$MERGED/config.json" ]] && return 0
  [[ -f "$RESULTS/sft/adapter/adapter_config.json" ]] || die "run the sft stage first"
  CUDA_VISIBLE_DEVICES=0 bounded "$TRAIN_ARL" merge-sft "${PROFILE[@]}" --base-model "$BASE_MODEL" \
    --adapter "$RESULTS/sft/adapter" --out "$MERGED"
}

grpo() { # reward
  finished "$1" && return 0
  merged
  local judge=(--judge fake)
  [[ "$1" == verifiable ]] || judge=(--judge llm)
  "$ARL" grpo-plan "${PROFILE[@]}" --reward "$1"
  bounded "$TRAIN_ARL" train-grpo "${PROFILE[@]}" --reward "$1" "${judge[@]}" --base-model "$MERGED"
}

evaluate() { # reward [--baseline]
  local marker="$RESULTS/done/eval-$1${2:-}"
  [[ -e "$marker" ]] && return 0
  finished "$1" || die "the grpo $1 run has not finished"
  merged
  bounded "$TRAIN_ARL" eval-trained "${PROFILE[@]}" --reward "$1" --base-model "$MERGED" ${2:+"$2"}
  mkdir -p "$RESULTS/done" && touch "$marker"
}

judge() {
  mkdir -p "$RESULTS/logs"
  JUDGE_MODEL="$(local_copy "$JUDGE_MODEL")"
  # shellcheck disable=SC2086 # JUDGE_FLAGS is a list of flags
  CUDA_VISIBLE_DEVICES=1 nohup "$VLLM" serve "$JUDGE_MODEL" --host 127.0.0.1 --port 8102 \
    --served-model-name judge --dtype half --max-model-len 8192 --gpu-memory-utilization 0.80 \
    $JUDGE_FLAGS >"$RESULTS/logs/judge.log" 2>&1 &
  echo $! >"$RESULTS/logs/judge.pid"
  for _ in $(seq 1 120); do
    curl -sf http://127.0.0.1:8102/v1/models >/dev/null && echo "judge up on GPU 1" && return 0
    sleep 5
  done
  die "the judge did not come up; see $RESULTS/logs/judge.log"
}

stage="${1:-}"
[[ "$stage" =~ ^(smoke|sft|grpo|judge|eval|week1|week2|stop)$ ]] || {
  sed -n '2,27p' "$0"
  exit 2
}
echo "base model: $BASE_MODEL; results: $RESULTS; resume from: ${RESUME_FROM:-nothing}"
case "$stage" in
  smoke)
    SMOKE="${SMOKE_DIR:-gpu/results-kaggle-smoke}"
    MERGED="/tmp/arl-smoke-merged"
    export ARL_DATA_DIR="$SMOKE" ARL_RUNS_DIR="$SMOKE/runlog" ARL_LEDGER_PATH="$SMOKE/ledger.json"
    # The smoke has its own hard cap: 70 min after setup began, whatever the steps do.
    export ARL_SESSION_STOP_HOURS="${SMOKE_HOURS:-1.17}"
    preflight
    sampler="$(sample_memory "$SMOKE/logs")"
    trap 'kill "$sampler" 2>/dev/null; peak_memory "$SMOKE/logs"' EXIT
    BASE_MODEL="$(local_copy "$BASE_MODEL")"
    # With the base model's tokenizer, the gpu tests also check the SFT data's chat template.
    ARL_TEST_BASE_MODEL="$BASE_MODEL" bounded "$VENVS/train/bin/python" -m pytest tests/gpu -q \
      -p no:cacheprovider
    "$ARL" sft-data --out "$SMOKE/sft/train.jsonl"
    CUDA_VISIBLE_DEVICES=0 bounded "$TRAIN_ARL" train-sft "${PROFILE[@]}" \
      --base-model "$BASE_MODEL" --data "$SMOKE/sft/train.jsonl" --out "$SMOKE/sft" \
      --merged-dir "$MERGED" --max-steps 3
    for steps in 1 2; do # the second call resumes from the first one's checkpoint
      bounded "$TRAIN_ARL" train-grpo "${PROFILE[@]}" --reward verifiable --judge fake \
        --run-id smoke --base-model "$MERGED" --steps "$steps" --tasks-per-step 2 --group-size 2
    done
    # 2 tasks x 1 trial: at most 36 calls (3 customer turns x 6 agent steps each), on this GPU.
    ARL_HARD_LIMIT="${ARL_HARD_LIMIT:-36}" bounded "$TRAIN_ARL" eval-trained "${PROFILE[@]}" \
      --run-id smoke --base-model "$MERGED" --limit 2 --trials 1
    grep -h '"event":"train_step"' "$SMOKE"/runlog/grpo/*/run.log |
      sed -n 's/.*"step_seconds":\([0-9.]*\).*/smoke GRPO step: \1 s for 4 episodes (a full step has 48)/p'
    ;;
  sft) restore && enough_time 45 && BASE_MODEL="$(local_copy "$BASE_MODEL")" && sft ;;
  grpo)
    [[ "${2:-}" =~ ^(verifiable|judge|mix)$ ]] || die "usage: stage.sh grpo verifiable|judge|mix"
    restore && enough_time 30 && BASE_MODEL="$(local_copy "$BASE_MODEL")" && grpo "$2"
    ;;
  judge) judge ;;
  eval)
    [[ "${2:-}" =~ ^(verifiable|judge|mix)$ ]] || die "usage: stage.sh eval REWARD [--baseline]"
    restore && enough_time 30 && BASE_MODEL="$(local_copy "$BASE_MODEL")" && evaluate "$2" "${3:-}"
    ;;
  week1)
    # Approved caps (2026-11-03), on the cumulative ledger in $RESULTS: two evaluations of at
    # most 2,160 calls each (30 tasks x 4 trials x 18 calls).
    export ARL_HARD_LIMIT="${ARL_HARD_LIMIT:-4320}"
    restore
    preflight
    sampler="$(sample_memory "$RESULTS/logs")"
    trap 'kill "$sampler" 2>/dev/null; peak_memory "$RESULTS/logs"' EXIT
    BASE_MODEL="$(local_copy "$BASE_MODEL")"
    enough_time 45 && sft
    enough_time 30 && grpo verifiable
    finished verifiable || exit 0 # stopped for the session limit; the next session resumes
    enough_time 30 && evaluate verifiable
    enough_time 30 && evaluate verifiable --baseline
    ;;
  week2)
    # Week 1's 4,320, plus 1,920 judge calls for each of the judge and mix runs and two more
    # evaluations of at most 2,160 calls each.
    export ARL_HARD_LIMIT="${ARL_HARD_LIMIT:-12480}"
    restore
    preflight
    sampler="$(sample_memory "$RESULTS/logs")"
    trap 'kill "$sampler" 2>/dev/null; peak_memory "$RESULTS/logs"' EXIT
    BASE_MODEL="$(local_copy "$BASE_MODEL")"
    curl -sf http://127.0.0.1:8102/v1/models >/dev/null || judge
    for reward in judge mix; do
      enough_time 30 && grpo "$reward"
      finished "$reward" || exit 0
      enough_time 30 && evaluate "$reward"
    done
    ;;
  stop)
    pid_file="$RESULTS/logs/judge.pid"
    [[ -f "$pid_file" ]] && kill "$(cat "$pid_file")" 2>/dev/null && echo "stopped the judge"
    rm -f "$pid_file"
    ;;
esac
