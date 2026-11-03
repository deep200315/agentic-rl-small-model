# Kaggle stages (primary GPU plan)

Kaggle's free 2× T4 16 GB (sm_75: fp16, no bf16), 12-hour sessions, 30 GPU-hours a week
(`../../../GPU_PLAN.md`). The vast.ai A100 stages in `gpu/` stay as the fallback.

**Not run yet.** Every hour below is an estimate, not a measurement. The smoke stage prints a
measured GRPO step time, and `arl grpo-plan --profile kaggle-t4 --step-seconds <s>` turns it into
hours.

## How it differs from the A100 plan

| | A100 80 GB (vast.ai, fallback) | Kaggle 2× T4 (`--profile kaggle-t4`) |
| --- | --- | --- |
| Base | Qwen3-4B-Instruct-2507, LoRA on the 16-bit model | the same model, Unsloth 4-bit base with a LoRA (QLoRA-style) |
| Precision | bf16 (`auto`) | fp16: SFT `fp16=True`, ART `engine_args.dtype="half"` and `trainer_args.fp16` |
| Context | 8,192 tokens | 4,096 tokens (`max_seq_length` and vLLM's `max_model_len`) |
| GRPO GPUs | one card: ART's vLLM sleeps during each update | verifiable: training on GPU 0, the rollout server on GPU 1 (ART dedicated mode); judge and mix: shared on GPU 0, the judge on GPU 1 |
| Judge | Qwen3-8B (bf16) on the same card | Qwen3-8B-AWQ (4-bit) on GPU 1, thinking off |
| Steps per run | 40 × 8 tasks × group of 6 (1,920 episodes) | the same, unless the smoke step time says it won't fit |
| Evaluation | base, SFT and the three trained models | SFT only (`--baseline`) and each trained model; the base model is skipped |
| Serving for evaluation | vLLM 0.33.0 (Project 1's pin, CUDA 13) | ART's own server (its vLLM 0.25.1 supports T4) |
| Sessions | one rental (`max_hours` 10) | as many 12 h sessions as it takes; every step resumes |

## Stages

| Stage | Command | Estimate | Notes |
| --- | --- | --- | --- |
| Setup | `bash gpu/kaggle/setup.sh` | 0.2–0.3 h per session | uv-managed Python 3.12 (Kaggle's image is 3.13); venvs in `/tmp`, so they are rebuilt each session |
| Smoke | `bash gpu/kaggle/stage.sh smoke` | ~0.25 h | `pytest tests/gpu`, 3 SFT steps with the 16-bit merge, GRPO 1 step then resumed to 2, a 2-task eval; output in `/tmp`, not saved |
| SFT | `stage.sh sft` | 0.3–0.5 h | 72 conversations, about 290 turns, 2 epochs, effective batch 16; the merge downloads the 16-bit model once (8 GB) |
| GRPO, verifiable | `stage.sh grpo verifiable` | 3–4 h | 40 steps; my guess is 4–6 min per step |
| Eval | `stage.sh eval verifiable` and `stage.sh eval verifiable --baseline` | ~0.5 h | 2 × 120 episodes (30 tasks × 4 trials) |
| Week 1 | `bash gpu/kaggle/stage.sh week1` in each session | **≈ 4.5–6 h of the 8 h** | SFT, then GRPO verifiable, then the two evals; finished steps are skipped |
| Judge | `stage.sh judge` (week 2) | 0.2 h per session | vLLM 0.25.1 on GPU 1 (`JUDGE=1 bash gpu/kaggle/setup.sh`) |
| GRPO, judge and mix | `stage.sh grpo judge` and `stage.sh grpo mix` | 4–5 h each | shared mode on GPU 0, plus 1,920 judge calls each |
| Week 2 | `bash gpu/kaggle/stage.sh week2` in each session | **≈ 9.5–11.5 h of the ~12 h** | judge, then GRPO judge and its eval, then GRPO mix and its eval |

## Sessions, checkpoints and resume

- **Session clock:** the stage script records the session's start (`ARL_SESSION_STARTED_AT`).
- **SFT:** saves a checkpoint at least every 30 min (`ARL_CHECKPOINT_MINUTES`) and stops itself
  when one more step, plus 10 min to write results, would pass 10.5 h (`ARL_SESSION_STOP_HOURS`).
  The next session resumes from the newest checkpoint.
- **GRPO:**
  - ART saves the LoRA after every update; the newest 3 are kept.
  - The trainer checks the clock before each step.
  - A rerun with the same run id (`grpo-<reward>`) resumes from ART's last checkpoint.
  - Resuming restores the curve and the hacking detector from the run folder.
  - Task batches come from (seed, step) alone, so a resumed run trains on exactly the batches an
    uninterrupted one would.
  - Only `steps` may change on resume.
- **Results:** everything goes to `$ARL_RESULTS` (default `/kaggle/working/arl-results`, saved
  with the session's output). The next session gets it back through `RESUME_FROM=<that output
  attached as an input>`.
- **Disk:** about 9 GB of Kaggle's 20 GB output limit (the merged SFT model is 8 GB).
- **Logs:** each session is its own runlog run, with every rollout, judge call, episode and step
  (`train_step` with `step_seconds`) under `$ARL_RESULTS/runlog`.

## Before a run

- **vastgpu:** only the owner starts a run, on their go-ahead, through `vastgpu --backend kaggle`
  (Project 2 is building it). `gpu/vastai.toml` gets the Kaggle stages once that backend's schema exists.
- **Call budget (approved 2026-11-03):** judge and evaluation calls count against
  `ARL_HARD_LIMIT` in the cumulative ledger `$ARL_RESULTS/llm_ledger.json`.
  - Caps: each evaluation at most 2,160 calls (about 492 expected); the judge and mix runs 1,920
    judge calls each.
  - `week1` defaults the limit to 4,320: two evaluations.
  - `week2` defaults it to 12,480: week 1's 4,320 plus 2 × 1,920 plus two more evaluations.
  - Single stages need `ARL_HARD_LIMIT` set by hand.
  - These calls cost Kaggle hours, not money. The budget that matters is GPU_PLAN.md's 8 h and
    12 h.
- **Judge (approved):** `Qwen/Qwen3-8B-AWQ`, downloaded on Kaggle only.
- **Cost:** Kaggle hours are free, so cost per resolved ticket uses the owner's reference rate:
  vast.ai's on-demand L4 24GB median, **$0.42/h** ("vast.ai on-demand median, L4, VASTAI.md live
  search 2026-11-03"). `stage.sh` sets these as the defaults of `ARL_GPU_USD_PER_HOUR` and
  `ARL_GPU_PRICE_SOURCE`. Every such number is labelled "priced at a reference L4 rate; training
  ran on free Kaggle T4".
- **4-bit:** every Kaggle-derived number says "4-bit". Evaluation labels read
  `bank-<reward> (step N, 4-bit)`, and the GRPO run's trainer reads "LoRA on a 4-bit base, fp16".
- **Model weights:** download once into a private Kaggle dataset and pass its path as `BASE_MODEL`
  (GPU_PLAN rule 3).
- **Unconfirmed until the smoke stage runs:**
  - ART 0.5.23 on T4: issues #176 and #344 were on older versions.
  - Its cu129 vLLM runtime with Kaggle's driver.
  - 4-bit bitsandbytes on T4 with ART's pin.
  - Unsloth's merge of a 4-bit base (it merges into the downloaded 16-bit weights).
  - `vllm==0.25.1` with `Qwen/Qwen3-8B-AWQ` on a T4.
