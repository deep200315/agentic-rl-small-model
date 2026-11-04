# Kaggle stages (primary GPU plan)

Kaggle's free 2× T4 16 GB (sm_75: fp16, no bf16), 12-hour sessions, 30 GPU-hours a week
(`../../../GPU_PLAN.md`). The vast.ai A100 stages in `gpu/` stay as the fallback.

**Not run yet.** Every hour below is an estimate, not a measurement.

Facts from Project 3's Kaggle runs (2026-11-03):

- **Hardware:** 2× Tesla T4 with 15 GB each, driver 580.178.04 (CUDA 13.0). That driver also runs
  ART's cu129 vLLM.
- **Software:** the image's Python is 3.13.16, and internet works.
- **Disk:** `/kaggle/working` holds 20 GB; the root overlay has about 967 GB free, so venvs and the
  merged model in `/tmp` fit.
- **Pitfall:** Kaggle sets `UV_SYSTEM_PYTHON`, which sends `uv pip install` to the image's Python.
  `setup.sh` unsets it, installs into its Python 3.12 venvs with an explicit `--python`, and
  stops if a venv comes out empty.
- **vastgpu:** 0.10.0, locked (0.9.0 cannot read the shared ledger). `push` ships committed code only and refuses a dirty sibling, so push from clean sibling clones at the locked commits when another session is editing one. The smoke stage prints a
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

The owner runs them through vastgpu (0.4.0), one at a time, in this order.
`gpu/vastai.toml` holds the stages; their kernels are `deepthanushk/vastgpu-agentic-rl-small-model-<stage>`.

```bash
VG="uv run --project ../00-vastgpu vastgpu"
```

```bash
VASTGPU_KAGGLE_USER=deepthanushk $VG push --stage weights --yes
```

| vastgpu stage | What runs | Estimate | Notes |
| --- | --- | --- | --- |
| `weights` (CPU) | `gpu/kaggle/weights.sh` | no GPU quota | Downloads Qwen3-4B-Instruct-2507 and Qwen3-8B-AWQ once into this kernel's output (about 14 GB). **Use `push` and `status` only: `pull` or `run-all` would download it all to the Mac.** |
| `cpucheck` (CPU) | `CPU_CHECK=1 JUDGE=1 setup.sh`, then `stage.sh cpucheck` | no GPU quota; hard limit 40 min after setup | Before any GPU session. It checks:<br>- the weight copy to `/tmp` (its MiB/s) and the disk around it;<br>- the SFT text format and its response-only masking, with the real tokenizer on real records (`pytest tests/gpu`; the CUDA tests skip);<br>- ART's own vLLM runtime: setup builds it (ART 0.5.23 keeps vLLM out of the training venv), and the check confirms its torch has T4 `sm_75` kernels;<br>- the judge's `vllm serve` line, and ART's engine arguments in that runtime, through vLLM's own parser (`gpu/kaggle/vllm_args.py`). |
| `smoke` | `setup.sh`, then `stage.sh smoke` | **hard limit 25 min after setup**; Kaggle kills the kernel at 36 min | `pytest tests/gpu`, 2 SFT steps and the merge, GRPO 1 step then resumed to 2 (2 tasks × groups of 4; fails if ART trained in neither step), a 2-task eval. Every step, the copy included, is capped at what is left of the 25 min |
| `week1` | `setup.sh`, then `stage.sh week1` | **≈ 10–20 h: two or three sessions** (projected from smoke v14); session 1 capped at 11.5 h | SFT about 0.2 h (9 steps); GRPO verifiable 7–17 h (40 steps of 48 episodes, about 10–25 min a step). GRPO stops 1.75 h before the session's own 10.5 h stop (`EVAL_RESERVE_HOURS`), so every session ends with an eval of its newest checkpoint (the step count in its label) and, once, the SFT-only baseline: 120 episodes each, 8 at a time, about 40 min each (projected). `week1-resume` continues |
| `week1-resume` | the same, from week1's output | the rest | only if week1 stopped for the session limit |
| `week2` | `JUDGE=1 setup.sh`, then `stage.sh week2` | **≈ 9.5–11.5 h of the ~12 h** | judge on GPU 1; GRPO judge and mix at 4–5 h each, plus their evaluations |
| `week2-resume` | the same, from week2's output | the rest | only if week2 stopped for the session limit |

- **What `pull` brings back:** `gpu/results-kaggle` (or `-smoke`): the SFT adapter, ART's newest 3
  LoRA checkpoints per run, the run folders, the runlog records and the ledger. That is small: the
  merged 8 GB SFT model is rebuilt in `/tmp` each session from the adapter (`arl merge-sft`).
  After the pull, `runlog validate-all` checks every session's records.
- **Finding inputs:** the stage script finds the weights and the previous session's results under
  `/kaggle/input` by name, because Kaggle doesn't document where it mounts them. Without the
  `weights` output it downloads from Hugging Face instead (`BASE_MODEL`, `JUDGE_MODEL` and
  `RESUME_FROM` override).
- **Setup time** counts toward the session clock, which starts when `setup.sh` begins.
- **If week1 needed `week1-resume`,** point `week2`'s `kernel_sources` at that kernel before
  pushing.

## Safeguards (from Project 3's Kaggle runs)

- **Preflight (under a minute, before anything heavy):** two GPUs visible, the setup venvs present,
  the cached weights found (or a note that they will download), torch sees both GPUs, free disk.
- **Hard time limits:** every long step runs under `timeout`, killed 10 min before the session
  limit. A hang, such as a stuck process or an NCCL wait, can't eat the quota. The smoke stage
  stops itself at 70 min after setup began.
- **NCCL:** every job is one process per GPU (no DDP), so no NCCL collective can hang. PyTorch's
  NCCL error handling is on all the same.
- **One GPU per job:** SFT and the merge are pinned to GPU 0 (`CUDA_VISIBLE_DEVICES=0`), so the
  Trainer can't spread a 4-bit model over both cards.
- **GPU memory (a T4 has 14.56 GiB usable):**
  - GPU 0: a 4-bit 4B base (about 3 GB) plus a LoRA, its AdamW state (LoRA parameters only) and
    activations with gradient checkpointing.
  - GPU 1: ART's rollout vLLM in dedicated mode at 0.80 of the card (about 11.6 GiB: 8 GB of fp16
    weights plus KV cache), or in week 2 the AWQ judge at 0.80.
  - `nvidia-smi` samples both GPUs every 2 s into `logs/gpu-memory.csv`; the peak per GPU is
    written to `logs/gpu-memory-peak.txt` when the stage ends, even when it fails.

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
  - `week1` defaults the limit to 4,320: two evaluations at their most. Session 1 spends about
    984 expected (its newest checkpoint and the baseline); an eval after a resume uses what is
    left and stops at the cap if it runs out.
  - `week2` defaults it to 12,480: week 1's 4,320 plus 2 × 1,920 plus two more evaluations.
  - Single stages need `ARL_HARD_LIMIT` set by hand.
  - These calls cost Kaggle hours, not money. The budget that matters is GPU_PLAN.md's hours
    for C (revised 2026-11-04 from smoke v14).
- **Judge (approved):** `Qwen/Qwen3-8B-AWQ`, downloaded on Kaggle only.
- **Cost:** Kaggle hours are free, so cost per resolved ticket uses the owner's reference rate:
  vast.ai's on-demand L4 24GB median, **$0.42/h** ("vast.ai on-demand median, L4, VASTAI.md live
  search 2026-11-03"). `stage.sh` sets these as the defaults of `ARL_GPU_USD_PER_HOUR` and
  `ARL_GPU_PRICE_SOURCE`. Every such number is labelled "priced at a reference L4 rate; training
  ran on free Kaggle T4".
- **Eager vLLM:** on the T4, ART's rollout server runs vLLM with `enforce_eager=True`, so there
  is no `torch.compile` and no CUDA graphs.
  - **Why:** vLLM's compile path imports `flashinfer.comm`, which loaded tilelang's CUDA-runtime
    stub, and the engine could not start (seventh smoke).
  - **What eager mode does:** in vLLM 0.25.1 it sets the compilation mode and the CUDA-graph mode
    to none (`config/vllm.py:1095-1101`), and the model never builds that backend.
  - **The cost:** rollouts are slower, by however much the smoke's GRPO step time shows; the
    compiled modes help little on a T4. The method does not change.
- **vLLM's V1 model runner, on every host:** ART's server gets `VLLM_USE_V2_MODEL_RUNNER=0`,
  set in our process before ART starts (`art_env.ART_SERVER_ENV`).
  - **Why:** vLLM 0.25.1 runs dense models on its V2 runner by default, and ART 0.5.23's
    policy-span patch fails on that runner's memory-profiling run at every engine start (eighth
    smoke).
  - **Not a T4 matter:** this holds on any GPU. ART itself chooses V1 where it needs to.
  - **The audit:** I read ART 0.5.23's eleven vLLM patches before the ninth smoke. The rest are
    runner-neutral, or apply only to DeepSeek-V4, Qwen3.5 (Blackwell), Gemma 4 or mixture-of-experts
    models. One more finding: the DeepSeek-V4 patches import vLLM's tilelang kernels on any CUDA
    host, which is what loads tilelang's CUDA-runtime stub. With eager mode nothing we use looks
    the runtime up that way at tensor-parallel size 1.
- **flashinfer binds the real libcudart, on every host:** a startup hook in ART's runtime venv
  makes flashinfer bind it before tilelang's CUDA-runtime stub loads. ART's plugin loads tilelang
  on any CUDA machine (ninth smoke), so this is not a T4 matter either.
- **4-bit:** every Kaggle-derived number says "4-bit". Evaluation labels read
  `bank-<reward> (step N, 4-bit)`, and the GRPO run's trainer reads "LoRA on a 4-bit base, fp16".
- **Model weights:** downloaded once, by the `weights` CPU stage, into its kernel output; the GPU
  stages mount it (GPU_PLAN rule 3). A private dataset path in `BASE_MODEL` works too.
- **First smoke, 2026-11-03 (kernel v1, vastgpu 0.7.0): failed, fixed, not yet re-run.**
  - **Session:** 16:06–16:46 UTC, 0.667 h. It exited 1 and never reached a training step.
  - **What passed:** setup; preflight (3 s); the 5 GPU tests; SFT data (72 records); runlog
    validation of the pulled output. The weights were found under
    `/kaggle/input/notebooks/deepthanushk/vastgpu-agentic-rl-small-model-weights/weights/`.
  - **What was slow:** loading the 4B base straight from that mount took about 36 min, at 7 s a
    tensor. Loading reads the safetensors at random through mmap, which the mount serves slowly.
    The stages now copy model folders to `/tmp/arl-weights` first: one sequential read per
    file, 4 at a time, timed in the log.
  - **What failed:** `RuntimeError: Unsloth: You must specify a formatting_func`, raised when
    the SFT trainer was created. Unsloth's SFTTrainer does not take prompt/completion data.
    The 4-bit path now trains on one rendered text per conversation, with the loss masked to
    the assistant turns by Unsloth's `train_on_responses_only`. The data is built and checked
    with the tokenizer alone, before the weights load.
  - **New check:** the smoke's GPU tests now check the real chat template on real SFT records.
  - **Peak memory:** GPU 0 3,271 MiB of 15,360; GPU 1 3 MiB.
- **Second smoke, 2026-11-03 (kernel v2, from clean clones of C `0323f62`): failed, CUDA out of memory in the first SFT step.**
  - **Time:** 18:08–18:18 UTC, 0.165 h. The 25-min limit was not reached.
  - **What passed:**
    - setup, including ART's vLLM runtime, built in 241 s;
    - preflight, 3 s;
    - the weight copy, 7,687 MiB in 42 s;
    - all 9 GPU tests, including Unsloth's response-only masking;
    - loading the 4-bit base, now 4 s against 36 min in v1;
    - the text-format SFT data, 72 conversations;
    - runlog validation of the pulled run.
  - **The failure:** `torch.OutOfMemoryError` in an MLP of the first forward pass, on GPU 0 with
    14.25 GiB allocated (peak 14,831 of 15,360 MiB). GPU 1 stayed idle.
  - **The memory timeline:** the model and data sat at about 3.4–3.7 GB, then memory jumped to
    14.8 GB within one 2-s sample.
  - **The batch:** 2 conversations, padding-free, about 4,960 tokens (from the 92 MiB
    allocation, tokens × 9,728 × 2 bytes).
  - **Likely cause:** activations kept for every layer, about 11 GB. With Unsloth's gradient
    checkpointing working, that batch needs about 1 GB.
  - **Not run:** GRPO and the eval, so there are no step times yet.
  - **Cause, from the source of the locked versions:** checkpointing was switched off by the
    trainer, not by Unsloth.
    - Unsloth's SFTTrainer writes `args.gradient_checkpointing` onto every layer
      (`unsloth/models/rl.py:431` and `:321-325`, through `for_training` at `llama.py:3512`).
    - That argument defaults to False (`transformers/training_args.py:896`), and TRL 0.20's
      SFTConfig keeps that default.
  - **Fixed in code** (the third smoke ran it):
    - the trainer gets `gradient_checkpointing=True`;
    - one conversation per micro-batch, 16 accumulated;
    - a 3,072-token cap. The longest of the 280 training conversations is 2,644 tokens, and SFT
      stops before loading the model if any would be truncated;
    - SFT stops before step 1 if no layer has checkpointing on;
    - after step 1 it logs the peak memory, and stops cleanly above 13 GiB.
- **Third smoke, 2026-11-03 (kernel v3, clean clones: C `8944aad`, Kaavali `ee0d853`, vastgpu `c0b5f54`): SFT passed; GRPO failed at once on an ART API change.**
  - **Time:** 18:40–18:53 UTC, 0.235 h; the week stood at 2.65 of 30 GPU-h after it. The 25-min limit was not reached.
  - **Setup and checks:** ART's vLLM runtime built in 69 s; preflight 3 s; the weight copy took
    42 s; all 10 GPU tests passed, including every SFT record fitting the 3,072 cap.
  - **SFT** (runlog `sft-20261103-184611-10d1`, valid), from its step-1 log lines:
    - lengths: 72 conversations, longest 2,597 tokens (`bank-003-te`), 0 truncated;
    - checkpointing: on in the trainer flag and in 37 of 37 modules;
    - memory after step 1: 5.08 GiB peak reserved (4.86 GiB allocated), against the 13 GiB limit.
    - **Step times:** step 1 took 97.7 s (16 micro-batches of one conversation, longest 2,597
      tokens), and the 3 steps took 204 s in all.
    - **Loss:** 0.914, 0.873, 0.610.
    - **Merge:** the merge to 16-bit finished and was saved to `/tmp/arl-smoke-merged`.
    - **Peak memory:** GPU 0 5,347 MiB of 15,360 for the whole stage; GPU 1 3 MiB.
  - **GRPO** (runlog `smoke-20261103T185232Z`, valid, status failed), 10 s after it started:
    - **Error:** `TypeError: TrainableModel.__init__() missing 1 required keyword-only argument: 'run_name'`.
    - **Why:** ART 0.5.23 requires `run_name` (`art/model.py:1511`) and uses it as the checkpoint
      folder (`_storage_name`, `model.py:1504`; `{art}/{project}/models/{run_name}/checkpoints/NNNN`,
      `utils/output_dirs.py:21,33`).
    - **Where else:** `art_eval.py` builds the same model, so the eval would have failed too.
      The GPU tests only checked that ART's names exist, not their arguments.
    - **Not run:** the GRPO steps and the eval, so there are no GRPO or eval step times yet.
    - **Fixed in code, waiting for smoke v4:**
      - GRPO and the eval pass the run id as `run_name`; the SFT-only baseline uses
        `<run id>-baseline`.
      - Every `train()` call passes `loss_fn="ppo"`.
      - `tests/gpu` now binds our arguments to ART's real `TrainableModel` and `train()`
        signatures, and checks the `loss_fn` options and default. It runs in the CPU check too.
      - A local check against ART 0.5.23 shows the binding fails without `run_name`, and offers
        `['cispo', 'ppo']` with default `cispo`.
  - **Every other ART call** used by GRPO and the eval matches 0.5.23 (read from its source).
    Two notes:
    - `LocalBackend.train` defaults to `loss_fn="cispo"` (`local/backend.py:1290`), not the
      clipped PPO surrogate this project calls GRPO.
    - Passing coroutines to `TrajectoryGroup` still works but is deprecated.
    - W&B logging is skipped without `WANDB_API_KEY` (`model.py:960`).
- **Fourth smoke, 2026-11-04 (kernel v4, clean clones: C `9f98e08`, Kaavali `ee0d853`, vastgpu `c0b5f54`): SFT passed again; GRPO's rollout server could not see a GPU.**
  - **Time:** 09:50–10:05 UTC, 0.257 h; the week stood at 2.90 of 30 GPU-h after it.
  - **Setup:** ART's vLLM runtime built in 159 s; the weight copy took 52 s.
  - **SFT** (`sft-20261104-095726-9237`, valid) matched v3:
    - checkpointing on in 37 of 37 modules;
    - 5.08 GiB peak reserved after step 1;
    - step 1 took 97.9 s, and the 3 steps 214 s;
    - loss 0.914, 0.873, 0.610.
  - **Peak memory:** GPU 0 5,327 MiB; GPU 1 173 MiB.
  - **GRPO** (`smoke-20261104T100349Z`, valid, failed):
    - **What worked:** the model registered under `run_name` `smoke`, which confirms the v3 fix.
      The run's config recorded `loss_fn` `ppo`, but no training step ran, so no loss was used.
    - **The failure:** 86 s in, ART's vLLM runtime server on GPU 1 exited at startup.
      Its log (`runs/smoke/art/arl-bank/models/smoke/logs/vllm-runtime.log`) shows:
      - Triton found 0 drivers;
      - "No CUDA runtime is found";
      - vLLM raised "Failed to infer device type".
    - **The driver is fine:** 580.178.04 supports CUDA 13.0, and the runtime is the cuda13 build
      with `sm_75`.
    - **What ART changes in that server's environment:**
      - it sets `CUDA_VISIBLE_DEVICES=1`, which is valid (`unsloth/service.py:218-220`);
      - it rebuilds `LD_LIBRARY_PATH` from its own venv's `nvidia/*/lib` folders and drops
        every inherited entry containing `/nvidia/` (`art/vllm_runtime.py:341-344`).
    - **Likely cause, not yet confirmed:** on Kaggle's GCP machines the driver's
      `libcuda.so.1` sits under `/usr/local/nvidia/lib64`, so the runtime loses the driver. The
      training process keeps the inherited path and sees both T4s.
    - **Not run:** the GRPO steps and the eval.
  - **Fixed in code, waiting for smoke v5:**
    - **Driver aliases:** before ART starts anything, GRPO, the eval and the check give each
      driver folder that ART would drop (one holding `libcuda.so.1` or `libnvidia-ml.so.1`) an
      alias symlink under `/tmp/arl-driver-libs`, at the front of `LD_LIBRARY_PATH`. ART's own
      copy of the environment then keeps it, and ART itself is not patched
      (`src/app/core/train/art_env.py`).
    - **Fail-fast check:** `arl art-runtime-check` now runs first in the smoke, week1 and week2.
      - It logs the `LD_LIBRARY_PATH` ART will hand its server (from ART's own builder) and
        whether `libcuda.so.1` is reachable there or in `ldconfig`. If neither, it stops in seconds.
      - It then registers a model as `train_grpo` does: same profile, so the same GPU split, and
        the same internal config. That starts the server.
      - It asks for a few tokens through ART's client, then closes the backend, which stops the
        server.
      - The result goes to `logs/art-runtime-check.json`.
    - **Checked against ART 0.5.23's real `_vllm_runtime_subprocess_env`** in a throwaway
      environment:
      - without the aliases, the server's path loses the driver;
      - with them, `libcuda.so.1` is reachable;
      - `tests/gpu` repeats this on the GPU host and in the CPU check.
- **Fifth smoke, 2026-11-04 (kernel v5, clean clones: C `e8ddfd2`, Kaavali `ee0d853`, vastgpu `c0b5f54`): the fail-fast check stopped it before SFT, as designed.**
  - **Time:** 10:37–10:44 UTC, 0.113 h; the week stood at about 3.0 of 30 GPU-h after it.
  - **Setup:** ART's runtime built in 67 s, preflight 3 s, the weight copy 52 s.
  - **The driver fix worked:** `/usr/local/nvidia/lib64` holds the driver, it is not in
    `ldconfig`, and its alias made `libcuda.so.1` reachable from the environment ART hands its
    server. That confirms the v4 diagnosis.
  - **The failure:** the server started on GPU 1 and loaded the model (GPU 1 peak 8,135 MiB;
    GPU 0 peak 3,067 MiB, the 4-bit trainer). Then vLLM reported "Engine core initialization
    failed".
  - **Not known:** the engine's own error. vLLM's log (`vllm-runtime.log`) was written under
    the check's working folder in `/tmp`, outside the saved output, so it did not come back.
  - **No runlog run:** the check does not open one, so `runlog validate` had nothing to read.
  - **Not run:** SFT, GRPO and the eval.
  - **Fixed in code, waiting for smoke v6:**
    - **Where the log goes:** the check's ART working folder is now `logs/art-check`, next to
      its JSON result inside the saved output. There ART writes the server's stdout and stderr,
      vLLM's engine included, to `art/arl-bank/models/preflight/logs/vllm-runtime.log`.
    - **On failure:** the last 80 lines of that log also go into the kernel log, the runlog run
      and the JSON.
    - **Runlog:** the check is now its own runlog run (experiment `preflight`), closed as failed
      on a failure.
    - **Aliases:** a driver folder listed twice gets one alias.
    - **Output size:** the check deletes its throwaway adapter and keeps the logs.
    - **Tests:**
      - the stage passes an `--out` inside the logs folder and no `/tmp` folder;
      - the log path follows `--out`;
      - on the GPU host, the path equals ART's own `get_model_dir` plus `logs/vllm-runtime.log`.
        I also checked that against ART 0.5.23 locally.
- **Sixth smoke, 2026-11-04 (kernel v6, clean clones: C `6e9ddee`, Kaavali `ee0d853`, vastgpu `c0b5f54`): the check crashed on a bug of mine 8 s in, before ART started.**
  - **Time:** 11:03–11:09 UTC, 0.096 h; the week stood at 3.11 of 30 GPU-h after it.
  - **The crash:** `ValidationError: 8 validation errors for LogLine`. runlog's run.log takes
    only text, numbers, true/false or null, and the check's first event passed the driver
    folder list and the alias map as they were. GRPO's and the eval's `art_driver_env` event had
    the same flaw.
  - **Not known yet:** vLLM's engine error. The server never started, so there is no new log.
  - **What came back:** the check's runlog run (`art-check-20261104-110841-f482`, valid, failed).
    No JSON came back, because only `ArtCheckFailed` was caught.
  - **The memory summary** read "0 MiB of 0 MiB": it set a GPU's total only when its usage rose
    above zero.
  - **Fixed in code:**
    - every structured event goes through `runlog_io.log_event`, which writes lists and dicts as
      JSON text;
    - the check's command writes its JSON on any error, with the traceback;
    - the memory summary always records each GPU's total.
  - **Tests:**
    - an integration test runs `gpu_art_check` through a real runlog run, with the same field
      shapes, for a failing and a passing check;
    - command tests check the JSON on a check failure and on a crash;
    - a bash test checks the zero-memory summary.
- **Seventh smoke, 2026-11-04 (kernel v7, clean clones: C `638bb1e`, Kaavali `ee0d853`, vastgpu `c0b5f54`): the check stopped it before SFT; this time vLLM's log came back.**
  - **Time:** 11:27–11:36 UTC, 0.144 h; the week stood at 3.26 of 30 GPU-h after it.
  - **The plumbing worked:**
    - the driver was reachable;
    - the server ran on GPU 1 (peak 8,263 MiB; GPU 0 3,067 MiB);
    - the log tail reached the kernel log, the JSON and the runlog run
      (`art-check-20261104-113407-7c89`, valid, failed);
    - the full log is in `logs/art-check/.../logs/vllm-runtime.log`.
  - **vLLM's engine error:** `AttributeError: …/site-packages/tilelang/lib/libcudart_stub.so:
    undefined symbol: cudaDeviceReset`.
  - **The chain:**
    - vLLM builds its `torch.compile` backend for the model (`compilation/decorators.py`,
      `VllmBackend`);
    - that imports the fusion passes, and `allreduce_rms_fusion.py` imports `flashinfer.comm`.
      That import is guarded only against `ImportError` (lines 74-82);
    - `flashinfer/comm/cuda_ipc.py:194` builds `CudaRTLibrary()`, which loaded the CUDA runtime
      library from tilelang's stub instead of the real one.
  - **The engine settings logged:** `enforce_eager=False`, dtype float16, max length 4,096.
  - **Not run:** SFT, GRPO and the eval.
  - **Fix, now made:** set `enforce_eager=True` in ART's engine arguments on the T4 profile, for
    all three rewards (`grpo_config`, then `internal_config`).
    - In vLLM 0.25.1 that sets the compilation mode and the CUDA-graph mode to none
      (`config/vllm.py:1095-1101`).
    - The model's compile wrapper then returns before building that backend
      (`compilation/decorators.py`, `do_not_compile`), so `flashinfer.comm` is never imported.
    - The cost: no CUDA graphs or compiled kernels for rollouts. The smoke's GRPO step time will
      measure it.
- **Eighth smoke, 2026-11-04 (kernel v8, C `9a37dbb`, eager vLLM): eager mode got past the compile path; the engine then failed in vLLM's memory-profiling run, inside ART's own patch.**
  - **Time:** 11:42–11:51 UTC, 0.151 h; the week stood at 3.41 of 30 GPU-h after it.
  - **The check's run:** runlog `art-check-20261104-114854-a614`, valid, failed.
  - **The engine got further:** it logged "Enforce eager set, disabling torch.compile and
    CUDAGraphs" and "Using V2 Model Runner", and loaded the model (GPU 1 peak 8,781 MiB).
  - **vLLM's error:** `KeyError: 'req_0_98f2f9a5d869a0b9'`, raised in `determine_available_memory`
    → `profile_run` → `_dummy_run` (`vllm/v1/worker/gpu/model_runner.py:559`) → ART's patched
    `execute_model` (`art_vllm_runtime/policy_spans.py:720`) → `_policy_context_from_runner`
    (line 1946).
  - **Why:** ART's patch looks up every request id in the batch in
    `scheduler_output.num_scheduled_tokens`. vLLM's dummy profile run lists `_dummy_req_{i}`
    there (`model_runner.py:505-565`), but its batch holds `req_0_<hash>`.
  - **When it happens:** every engine start. vLLM 0.25.1 picks the V2 runner by default for
    dense generation models whenever Triton is present (`config/vllm.py:519-574`), and Qwen3-4B
    is dense. Eager mode did not cause it; compile mode never reached this step.
  - **The V1 runner:** its dummy run never calls `execute_model` (`gpu_model_runner.py`,
    `_dummy_run`; `profile_run` at line 6350), so ART's patch sees only real batches there.
  - **Fix, now made:**
    - set `VLLM_USE_V2_MODEL_RUNNER=0` (`vllm/envs.py:1867`) in this process's environment
      before ART starts its server, next to the driver aliases (`prepare_art_server_env`). ART's
      own copy of the environment carries it to the server, so ART is not patched. The check
      reads it back from ART's real builder and stops in seconds if it is missing;
    - keep eager mode;
    - a unit test, plus a GPU-host test through ART's real environment builder.
  - **Not run:** SFT, GRPO and the eval.
- **Ninth smoke, 2026-11-04 (kernel v9, C `efb15e9`, eager vLLM, V1 runner): the V1 runner and eager mode held; the tilelang stub came back through vLLM's kernel warm-up.**
  - **Time:** 12:12–12:20 UTC, 0.134 h; the week stood at 3.54 of 30 GPU-h after it.
  - **The check's run:** runlog `art-check-20261104-121734-25f9`, valid, failed. Its JSON shows
    `server_env` `VLLM_USE_V2_MODEL_RUNNER=0`.
  - **The engine got further:**
    - eager mode and `TRITON_ATTN` (FlashAttention 2 needs compute capability 8.0+, so vLLM
      skipped it);
    - memory profiling and KV-cache set-up passed (GPU 1 peak 11,717 MiB; GPU 0 2,999 MiB).
  - **The error:** `compile_or_warm_up_model` → `kernel_warmup`
    (`vllm/model_executor/warmup/kernel_warmup.py:46-48`) imports `minimax_m3_msa_warmup`
    unconditionally. That imports the MiniMax-M3 model, then `fused_allreduce_gemma_rms_norm`,
    then `allreduce_rms_fusion`, then `flashinfer.comm`. Its `cudart = CudaRTLibrary()` picked
    `tilelang/lib/libcudart_stub.so` again (`undefined symbol: cudaDeviceReset`).
  - **The root cause** (flashinfer 0.6.13, tilelang 0.1.9, from ART's runtime lock):
    - flashinfer's `find_loaded_library("libcudart")` takes the first `/proc/self/maps` line
      containing "libcudart" (`flashinfer/comm/cuda_ipc.py:43-67`), and the stub's name passes
      its check;
    - the module creates its handle at import (`:194`);
    - tilelang's compiled libraries bring the stub in when ART's DeepSeek-V4 patches import
      vLLM's tilelang kernels, on any CUDA host;
    - loaded later, the stub maps at a lower address, so it comes first.
  - **No switch fixes it:** tilelang's light import exists only under `python -m tilelang.autodd`
    (`tilelang/env.py:343-347`), and vLLM's tilelang kernels need the full `@tilelang.jit`.
  - **Not run:** SFT, GRPO and the eval.
  - **Fixed in code, waiting for smoke v10:**
    - **Why tilelang stays:** ART registers its patches as a vLLM `general_plugins` entry point,
      run in every server process. Its DeepSeek-V4 step imports
      `vllm.models.deepseek_v4.nvidia.model` (`dsv4_patches.py:39`), which imports the tilelang
      kernels (`nvidia/model.py:21`). Removing tilelang, or turning ART's plugin off, would
      break ART.
    - **The hook:** setup installs a startup hook into ART's runtime venv (`arl
      art-runtime-hook`; `src/app/core/train/art_runtime_hook.py`). A `.pth` file imports torch,
      which maps the real libcudart, and then `flashinfer.comm`, which binds to it, before vLLM
      loads any plugin. ART, vLLM and flashinfer are untouched; `ARL_CUDART_FIRST=0` turns it off.
    - **The import probe**, about 10 to 30 s and before any model loads, runs in ART's runtime
      interpreter with ART's server environment:
      - ART's plugin as vLLM loads it, which loads tilelang;
      - `flashinfer.comm`, vLLM's kernel warm-up modules (the ninth smoke's path) and its compile
        backend (the seventh's);
      - it reports the library flashinfer's handle is bound to, and stops the check if that is
        the stub or an import fails.
- **Tenth smoke, 2026-11-04 (kernel v10, C `eebe427`): the hook worked and the engine got past warm-up; ART's server then could not find the LoRA adapter at a relative path.**
  - **Time:** 16:34–16:42 UTC, 0.127 h; the week stood at 3.67 of 30 GPU-h after it.
  - **The check's run:** runlog `art-check-20261104-163917-17a1`, valid, failed.
  - **The import probe passed in 35.5 s:** flashinfer was bound to the real
    `nvidia/cu13/lib/libcudart.so.13`, with tilelang and the hook both loaded. The engine then
    got past memory profiling and the kernel warm-up (GPU 1 peak 12,265 MiB).
  - **The failure:** `LoRAAdapterNotFoundError: … No adapter found for gpu/results-kaggle-smoke/
    logs/art-check/art/arl-bank/models/preflight/checkpoints/0000`.
  - **Why:** the path is relative, and ART starts its vLLM server in the runtime's own folder
    (`_vllm_runtime_subprocess_cwd`, `art/vllm_runtime.py:591-596`), not ours. vLLM then tried
    the path as a Hugging Face repo id.
  - **Where else:** GRPO (`art_grpo.py:228`) and the eval (`art_eval.py:51`) build ART's backend
    from the same relative results folders (`ARL_RUNS_DIR="$SMOKE/runlog"`); v4's GRPO path was
    relative too. They would fail the same way.
  - **Fix, now made:** every path ART receives is made absolute first. That covers the backend
    folder in GRPO, the eval and the check (`art_grpo.art_path`), and a local base model
    (`model_source`; a Hugging Face id is left alone). A test writes ART's checkpoint layout from
    our folder and reads it back from a different working directory, standing in for ART's.
  - **Not run:** SFT, GRPO and the eval.
- **Eleventh smoke, 2026-11-04 (kernel v11, C `f3006ce`): the ART check, SFT and the first GRPO rollouts all ran; ART then refused to train on the rollouts' replies.**
  - **Time:** 16:47–17:16 UTC, 0.483 h; the week stood at 4.15 of 30 GPU-h after it.
  - **Records:** runlog `art-check-20261104-165230-2812`, `sft-20261104-165632-0fec` and
    `grpo/smoke-20261104T170242Z`, all valid; the kernel log is `kernel-log-v11.txt`. v10's
    records moved to `v10/`.
  - **The ART check passed:** import probe 41.0 s, server ready in 111.8 s, reply "ready".
  - **SFT passed:** 3 steps in 219.6 s, loss 0.91 → 0.87 → 0.61, step-1 peak 5.1 GiB reserved,
    the longest conversation 2,597 tokens, checkpointing on in all 37 modules.
  - **GRPO's rollouts ran:** 4 episodes (2 tasks × 2) and 17 calls to ART's vLLM, 3.1–38.0 s
    each; 3 of the 4 episodes passed. Peak memory: GPU 0 5,347 MiB, GPU 1 12,389 MiB.
  - **The failure:** `RuntimeError: Trainable Choice is missing vLLM prompt_token_ids/token_ids`
    in `backend.train`, from ART's tokenizer (`art/preprocessing/tokenize.py:705-709`).
  - **Why:** ART trains on the token ids vLLM generated, not on re-tokenized text. Its own client
    asks for them (`return_token_ids`, `art/model.py:724-731`) and copies them, the completion
    count and its policy-token spans onto each Choice (`model.py:109-196`). Our rollouts made a
    plain OpenAI client from the server's address, so the replies had none of it.
  - **The hang:** nothing closed ART's backend after the error. Python waited 300 s for ART's
    threads, the run log closed as failed at 17:10:55, and the process stayed up until the step's
    834 s limit stopped it (exit 124).
  - **Fix, now made:**
    - Rollouts call ART's own client (`model.openai_client()`), handed from the episode threads to
      the event loop that owns it (`art_agent.LoopCompletions`).
    - A reply without the token ids stops the rollout at once, not after the gather.
    - The ART check asks with `logprobs` like a rollout and fails if the reply lacks the token
      ids, so this shows up in 2 minutes, before SFT.
    - GRPO, the eval and the check close ART's backend on every exit, within 120 s.
    - A CPU test runs `train_grpo` end to end against a stand-in ART with the same refusal.
  - **Not run:** the GRPO update, the eval.
- **Twelfth smoke, 2026-11-04 (kernel v12, C `c93e03f`): everything ran to the end of the eval, which then could not write to its database; and ART skipped both GRPO updates.**
  - **Time:** 17:32–17:56 UTC, 0.403 h; the week stood at 4.55 of 30 GPU-h after it.
  - **Records:** runlog `art-check-20261104-173657-e60e`, `sft-20261104-174055-eb90`,
    `grpo/smoke-20261104T174639Z` and `…T175009Z`, and `eval-trained-20261104-175324-259a`, all
    valid; the kernel log is `kernel-log-v12.txt`. v11's records moved to `v11/`.
  - **The ART check passed:** import probe 36.4 s, ready in 113.0 s, and the reply carried the
    token ids.
  - **SFT:** 3 steps in 196 s, loss 0.91 → 0.87 → 0.61, step-1 peak 5.1 GiB.
  - **GRPO, both calls:** 8 episodes and 33 rollout calls (2.8–43.2 s each), 109 s and 118 s per
    step. The second call resumed from the first one's checkpoint. Peak memory: GPU 0 5,367 MiB,
    GPU 1 12,387 MiB.
  - **The eval:** 2 tasks × 1 trial on the step-2 model, 8 calls through the budgeted client (cap
    36); neither task passed. Its runlog closed as succeeded.
  - **The failure:** after the eval, `eval-trained` imports its run into the dashboard database,
    and SQLite could not open the file. The smoke moved the data, runs and ledger paths into its
    own folder but not `ARL_DATABASE_URL`. That still pointed at `gpu/results-kaggle/arl.db`, a
    folder only week1 creates. week1 was not affected; the CPU check had the same gap.
  - **Found too, and more important:** ART printed "Skipping tuning as there is no suitable data"
    at both steps. Every group of 2 had one reward (one group passed both, three failed both), so
    there was no advantage to train on and no update ran. The training step itself is still
    untested on the T4.
  - **Fixed in code:**
    - One stage function sets every output path (data, runs, database, ledger) under a stage's
      folder and creates the folder. Every stage uses it, and a test checks that nothing else
      sets these paths.
    - Each GRPO step's log line now carries ART's own update numbers: trainable groups, loss and
      trainer seconds.
    - The smoke's GRPO runs groups of 4 (8 episodes a step), and it fails if no step trained.
    - Its SFT stops after 2 steps instead of 3 to pay for the larger groups inside the 25 min.
      v3, v11 and v12 each ran 3 SFT steps already. v12 used about 20 of the 25 min.
- **Thirteenth smoke, 2026-11-04 (kernel v13, C `62118d9`): the database fix and 2-step SFT held; GRPO's first step then stalled with no request reaching vLLM until the time limit.**
  - **Time:** 18:11–18:42 UTC, 0.514 h; the week stood at 5.07 of 30 GPU-h after it, which is
    the smoke budget (about 5.2) less 0.13.
  - **Records:** runlog `art-check-20261104-181836-a770`, `sft-20261104-182230-c0cf` and
    `grpo/smoke-20261104T182720Z`, all valid; ART's server log is `logs/art-grpo/`. The kernel
    log is `kernel-log-v13.txt`. v12's records moved to `v12/`.
  - **Before GRPO:**
    - The ART check passed, with the token ids.
    - SFT ran 2 steps in 148 s (loss 0.91 → 0.87, step-1 peak 5.06 GiB).
    - The weight copy took 62 s; it was 43 s in v12.
  - **The failure:** the first GRPO call's gather finished 0 of 8 episodes in 13.6 min. The step
    was then stopped at its 905 s limit (exit 124), and the eval did not run.
    - Only 7 rollout calls began, all at 18:28:50, and none reached vLLM: its log has no request
      line.
    - They were cancelled at the limit after 816 s.
  - **Why: a thread-pool deadlock.**
    - The episodes ran on the event loop's default thread pool (`asyncio.to_thread`). That pool
      has min(32, CPUs + 4) threads: 8 on Kaggle's 4 CPUs.
    - ART's process watcher holds one of them while its vLLM server runs
      (`asyncio.to_thread(process.wait)`, `art/utils/lifecycle.py:207-208`). That is also why
      v11's process waited 300 s for a thread at exit.
    - 7 episodes took the other 7 threads and waited on the event loop for ART's client
      (`LoopCompletions`). The client needs a pool thread to open its connection (asyncio's
      `getaddrinfo`), and none was left.
    - v12's 4 episodes left threads free. week1's 48 would have stalled for certain.
  - **Fix, now made:**
    - Each GRPO step's episodes (and their scoring) run on their own pool, one thread per
      episode (`art_grpo.episode_pool`), never on the loop's.
    - A CPU test reproduces v13 against a stand-in ART: a default pool of 8, one held thread, a
      client that needs a pool thread to connect, and 8 episodes. With the old code it stalls and
      fails at its 60 s limit; with the fix it finishes.
  - **Not run:** the GRPO update, the resume and the eval. A GRPO update has still not run on
    the T4.
- **Fourteenth smoke, 2026-11-04 (kernel v14, C `290ed89`): passed. A GRPO update ran on the T4, the resumed call and the eval ran, and everything was recorded.**
  - **Time:** 18:54–19:24 UTC, 0.495 h; the stage used about 23 of its 25 min. The week stood
    at 5.56 of 30 GPU-h after it.
  - **Records:** runlog `art-check-20261104-190147-869c`, `sft-20261104-190600-112f`,
    `grpo/smoke-20261104T191053Z` and `…T191559Z`, and `eval-trained-20261104-192018-0db9`, all
    valid; the eval's run is also in the smoke's database. ART's server log (the eval's) is in
    `logs/art-server/`; the kernel log is `kernel-log-v14.txt`. v13's records moved to `v13/`.
  - **The ART check:** ready in 115.6 s, with the token ids.
  - **SFT:** 2 steps in 139 s (step 1: 99.9 s at a 5.1 GiB peak; step 2: about 39 s); loss 0.91 →
    0.87.
  - **GRPO step 0:** 8 episodes and 36 calls, 6 of 8 passed. The bank-016-hi group was mixed, so
    ART trained it: 1 group, loss 0.067, 69 s in the trainer. The step took 200 s; GPU 0 peaked
    at 9,309 MiB in the update.
  - **GRPO step 1 (the resumed call):** 8 episodes and 38 calls, all failed. Both groups were
    uniform, so ART skipped the update. The step took 176 s.
  - **The eval:** 2 tasks × 1 trial on the step-2 model, 8 calls (cap 36), neither passed.
    217 s including the server start; about 75 s per episode, one at a time.
  - **Rollout speed:** vLLM had a 23,904-token KV cache, about 11 conversations of 2k tokens at
    once. It generated about 10 tokens/s for one request and about 27 tokens/s in all with up to
    8 episodes at once. Calls took 3.4–81.4 s (mean 17–24 s).
  - **What it does not show:** a full step's 48 episodes, a step with many trainable groups, and
    120-episode evaluations. Those times are projections (the week1 row above).
  - **Found after the pull:** all 74 rollout call records had no episode id. The episodes'
    own thread pool (v13's fix) did not carry the runlog's current item, a context variable,
    into its threads. Fixed (`art_grpo.in_thread` runs each episode in a copy of the context),
    with a test that fails without it.
- **CPU check, 2026-11-03: passed on v4.** Kaggle CPU sessions, no GPU quota: v1–v4 took 0.68 h in all.
  - **Pushed from:** clean sibling clones. C `2f77724`, Kaavali `ee0d853`, runlog `417252e`,
    vastgpu `v0.9.0`.
  - **Weight copy:** the 4B base, 7,687 MiB, in 57 s; the 8B AWQ judge, 5,831 MiB, in 56 s
    (100–190 MiB/s across runs). 927 GB of disk was free afterwards.
  - **ART's vLLM runtime:** built during setup in 62–68 s: vLLM 0.25.1, torch 2.11.0+cu130 with
    `sm_75`. Preflight took 13–17 s.
  - **With the real tokenizer on real SFT records (72 records):** these pass:
    - one trained span per assistant turn, with no tool result in any span;
    - the turn headers keep the same token ids in context;
    - Unsloth's own response-only masking trains exactly the assistant turns.
  - **vLLM's own parser:** it accepts the judge's `vllm serve` line (fp16, 8,192 tokens, reasoning
    parser qwen3, thinking off) and ART's engine arguments for all three rewards. The compiled
    kernels are installed in both vLLMs. vLLM 0.25 names them `_C_stable_libtorch`, so its
    "No module named 'vllm._C'" warning on a CPU is harmless.
  - **Not checked on a CPU:** the CUDA tests, and vLLM's model-config inspection, which imports
    the GPU attention kernels. The smoke covers both.
  - **What each run found:**
    - v1: the version list asked the training venv for vLLM;
    - v2: vLLM cannot build its parser without detecting a device;
    - v3: ART's vLLM plugins import CUDA kernels.
- **Unconfirmed until the smoke stage runs:**
  - ART 0.5.23 on T4: issues #176 and #344 were on older versions.
  - ART's vLLM runtime on a T4. ART picks CUDA 12 or 13 from `nvidia-smi`; it is pinned to cuda13, the profile Kaggle's driver reports, and setup builds it before the smoke's clock starts. The CPU check confirms the build, not that it runs on a GPU.
  - 4-bit bitsandbytes on T4 with ART's pin.
  - Unsloth's merge of a 4-bit base (it merges into the downloaded 16-bit weights).
  - How fast `/kaggle/input` reads sequentially (the copy logs its MiB/s).
  - SFT on the 4-bit path with `train_on_responses_only`.
  - `vllm==0.25.1` with `Qwen/Qwen3-8B-AWQ` on a T4.
