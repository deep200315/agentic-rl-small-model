# GPU stages (vast.ai, the fallback)

The primary plan is Kaggle's free 2× T4 (`gpu/kaggle/README.md`). This A100/H100 path on vast.ai
is the fallback (`--profile a100`).

Not run yet. Everything here is ready to launch; no GPU number exists until it runs.

One instance does the whole pipeline, so the base model downloads once:

| Step | Command (on the instance) | Writes |
| --- | --- | --- |
| Setup | `bash gpu/setup.sh` | `.venv`, `gpu/.venv-train` (ART 0.5.23), `gpu/.venv-vllm` (vLLM 0.33.0), `gpu/results/host.txt` |
| Smoke | `bash gpu/stage.sh smoke` | `gpu/results/smoke/` (5 SFT steps, 2 tiny GRPO steps with the judge up), `smoke/memory.txt` (peak GPU memory) |
| SFT | `bash gpu/stage.sh sft` | `gpu/results/sft/{adapter,merged}`, an `sft-*` run folder |
| Judge | `bash gpu/stage.sh judge` | judge vLLM on 127.0.0.1:8102 |
| GRPO | `bash gpu/stage.sh grpo verifiable` (then `judge`, `mix`) | `gpu/results/runs/grpo-<reward>-*/` (curve, hacking examples, LoRA checkpoints) |
| Serve | `bash gpu/stage.sh serve <run id>` or `serve-base` | vLLM on 127.0.0.1:8000 |
| Eval | `bash gpu/stage.sh eval <model> <policy\|baseline>` (`PLAN=full` for all 120 tasks) | `gpu/results/runs/eval-policy-*/` |
| All | `bash gpu/stage.sh all` | all of the above, in order |

With vastgpu (00-vastgpu): `gpu/vastai.toml` defines the `smoke` and `all` stages. It is a draft
against vastgpu's schema while that tool is being finished.

## Before launching

- **Instance:** 1x H100 SXM or A100 80GB, a driver for CUDA 13 (`cuda_vers>=13.0`; vLLM 0.33.0
  has CUDA 13 wheels only), 200 GB disk, image `pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel`.
- **Code:** copy committed code only (`git archive HEAD`) of this repo and of `04-kaavali`, side by
  side under `/workspace/`.
- **Models (approved, downloaded on the GPU host only):** base `Qwen/Qwen3-4B-Instruct-2507`
  (about 8 GB) and judge `Qwen/Qwen3-8B` (about 16 GB), served with thinking off
  (`--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}'`).
  `BASE_MODEL`, `JUDGE_MODEL`, `JUDGE_FLAGS` and `JUDGE_GPU_UTIL` override them.
- **Call budget:** every judge call during GRPO and every evaluation call counts against
  `ARL_HARD_LIMIT` (ledger `gpu/results/llm_ledger.json`).
  - Smoke: 8 judge calls.
  - GRPO: `arl grpo-plan --reward judge` prints the judge calls of one run: 1,920 with the
    defaults, the same for `mix`, none for `verifiable`.
  - Evaluation: the default plan is 30 held-out tasks x 4 trials (about 500 agent calls); `PLAN=full`
    is 120 x 4. The `all` stage evaluates five models (base, SFT, three GRPO runs).
  - So `all` with the defaults is about 3,840 judge calls plus about 2,500 evaluation calls, all to
    self-hosted models.
- **Price:** `ARL_GPU_USD_PER_HOUR` must be the instance's real `dph` (vastgpu fills `{dph}`);
  evaluation refuses to run without it.

## GPU memory: judge and GRPO on one 80 GB card

On paper (not measured), with the defaults:

| Process | Share | What it holds |
| --- | --- | --- |
| Judge vLLM (Qwen3-8B, bf16) | 0.30 x 80 GB = 24 GB | about 16.4 GB weights, the rest KV cache |
| ART's vLLM (Qwen3-4B, bf16) | 0.50 x 80 GB = 40 GB | about 8 GB weights, the rest KV cache; it sleeps during each update |
| Unsloth LoRA update and CUDA contexts | the remaining ~16 GB, plus what ART's vLLM frees while asleep | 4B weights, LoRA, activations |

The smoke stage measures it: the judge is up while two GRPO steps run, and `nvidia-smi` is
sampled every second into `gpu/results/smoke/memory.txt`. vLLM's shares are fixed by the
settings above, so the smoke peak is close to the real one; only the update's activations grow
with longer sequences.

If the smoke stage runs out of memory or its peak share is above 0.95, the fallback is, in order:

1. `JUDGE_MODEL=Qwen/Qwen3-8B-FP8`: the same judge with FP8 weights (about half the weight
   memory), still on one GPU. This is the default fallback, because it keeps the approved judge
   and the single rental.
2. A second instance for the judge: start `bash gpu/stage.sh judge` there and point
   `ARL_JUDGE_BASE_URL` at it through an SSH tunnel.

Which one was used goes in the README with the smoke stage's `memory.txt`.

## Alternative base model: NVIDIA Nemotron Nano

`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` is the documented alternative (`BASE_MODEL=...`). vLLM's
recipe serves it with `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and its own
reasoning-parser plugin (`--reasoning-parser nano_v3`), so `SERVE_FLAGS` in `gpu/stage.sh` would
change from `hermes` to `qwen3_coder`. Unconfirmed: whether ART 0.5.23 and its Unsloth version can
train it (the research found no Nemotron support stated for ART). The smoke stage is the check.

## Back on the Mac

```bash
vastai copy C.<instance id>:/workspace/08-agentic-rl-small-model/gpu/results/ local:gpu/results/
```

```bash
uv run arl import gpu/results/runs/*
```

The frontier model is evaluated from the Mac (`uv run arl eval --agent frontier`), once the
provider, model, prices and call count are agreed.

## Trainer choice

ART (OpenPipe, 0.5.23) with its Unsloth LoRA backend, checked against the docs on 2026-11-03:

1. The rollout is our own Python: Kaavali's scripted customer talks between tool calls, which
   ART takes as plain messages. TRL 1.17's `environment_factory` loop has no documented way to
   add user turns mid-episode (only the experimental token-level `rollout_func`), and verl
   removed its `interaction` (simulated user) module in 0.8.0.
2. One GPU: ART's vLLM sleeps while Unsloth trains the LoRA, then wakes.
3. The same agent code runs in training and evaluation: ART serves an OpenAI-compatible endpoint
   with the hermes tool parser, as `vllm serve` does for the evaluation.
4. Checkpoints are plain LoRA adapters that vLLM serves with `--lora-modules`.

Unconfirmed until the smoke stage runs: that ART loads the merged SFT folder as `base_model`,
that `logprobs=True` is what its trainer expects on each Choice, its `InternalModelConfig`
engine-args name, and TRL 0.20's `completion_only_loss` / `max_length` names (ART pins TRL 0.20).
