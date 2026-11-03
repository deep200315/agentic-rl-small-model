# GPU stages (vast.ai)

Not run yet. Everything here is ready to launch; no GPU number exists until it runs.

One instance does the whole pipeline, so the base model downloads once:

| Step | Command (on the instance) | Writes |
| --- | --- | --- |
| Setup | `bash gpu/setup.sh` | `.venv`, `gpu/.venv-train` (ART 0.5.23), `gpu/.venv-vllm` (vLLM 0.33.0), `gpu/results/host.txt` |
| Smoke | `bash gpu/stage.sh smoke` | `gpu/results/smoke/` (5 SFT steps, 2 tiny GRPO steps) |
| SFT | `bash gpu/stage.sh sft` | `gpu/results/sft/{adapter,merged}`, an `sft-*` run folder |
| Judge | `bash gpu/stage.sh judge` | judge vLLM on 127.0.0.1:8102 |
| GRPO | `bash gpu/stage.sh grpo verifiable` (then `judge`, `mix`) | `gpu/results/runs/grpo-<reward>-*/` (curve, hacking examples, LoRA checkpoints) |
| Serve | `bash gpu/stage.sh serve <run id>` or `serve-base` | vLLM on 127.0.0.1:8000 |
| Eval | `bash gpu/stage.sh eval <model> <policy\|baseline>` | `gpu/results/runs/eval-policy-*/` |
| All | `bash gpu/stage.sh all` | all of the above, in order |

With vastgpu (00-vastgpu): `gpu/vastai.toml` defines the `smoke` and `all` stages. It is a draft
against vastgpu's schema while that tool is being finished.

## Before launching

- **Instance:** 1x H100 SXM or A100 80GB, a driver for CUDA 13 (`cuda_vers>=13.0`; vLLM 0.33.0
  has CUDA 13 wheels only), 200 GB disk, image `pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel`.
- **Code:** copy committed code only (`git archive HEAD`) of this repo and of `04-kaavali`, side by
  side under `/workspace/`.
- **Models:** `Qwen/Qwen3-4B-Instruct-2507` (about 8 GB) is the base and, by default, the judge
  (`BASE_MODEL`, `JUDGE_MODEL` override them). Both need the owner's go-ahead.
- **Call budget:** every judge call during GRPO and every evaluation call counts against
  `ARL_HARD_LIMIT` (ledger `gpu/results/llm_ledger.json`). `arl grpo-plan --reward judge` prints
  the judge calls of one run (1,920 with the defaults; `mix` the same, `verifiable` none). One
  evaluation is 120 held-out tasks x 4 trials, each episode a few agent calls.
- **Price:** `ARL_GPU_USD_PER_HOUR` must be the instance's real `dph` (vastgpu fills `{dph}`);
  evaluation refuses to run without it.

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
