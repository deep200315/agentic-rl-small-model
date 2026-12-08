# Small model beats a big one: agentic RL for tool use

Train a 3–8B open model with GRPO on a multi-turn, tool-using customer-support task, and compare it
with a frontier API model on task success, pass^k and **cost per resolved ticket**. The task is
Kaavali's banking support domain (Project 4): customers write in Telugu, Hindi, English or
code-mixed Telugu–English, and the agent works through five tools against a fake bank under a
written policy.

The project also compares three reward types on the same task: verifiable task checks, an LLM
judge, and a mix of the two. A reward-hacking detector flags episodes where the reward is high but
the task checks failed, and saves them as examples.

> **Status (built on a Mac with no NVIDIA GPU).** The environment, rewards, hacking detector,
> rollout loop, metrics, API and dashboard run here, with a toy policy and a fake judge. Those
> numbers check that the pipeline works; they say nothing about any model. The GPU stages (SFT,
> GRPO with ART, vLLM serving, evaluation) passed a smoke run on Kaggle 2×T4 (see GPU stages
> below), but the full training runs haven't been done, so no trained-model number appears anywhere
> in this repo yet. The frontier model's numbers are
> measured.

**Scorecard: [EVALS.md](EVALS.md).** It lists every measured number with its 95% CI, n, date and
runlog run id, says what is not measured yet and what that needs, and gives the commands to
reproduce each number. `make eval-gate` recomputes them all, with no calls, and checks them
against `evals/thresholds.yaml`.

## Quick start

```bash
uv sync
```

```bash
uv run arl demo
```

This builds the SFT data, runs three toy GRPO runs (one per reward type), evaluates the toy policy
and a scripted stand-in for the frontier model on the default evaluation plan (30 held-out tasks),
and loads everything into SQLite (`arl.db`). It takes about 15 s. Run folders go to `.arl/runs/<run_id>/`.

```bash
uv run arl runs
```

Dashboard: build it once, then the API serves it on http://127.0.0.1:8008 (OpenAPI docs at `/docs`).

```bash
cd web && npm install && npm run build && cd ..
```

```bash
uv run arl serve
```

For dashboard development, run `cd web && npm run dev` in a second shell (Vite on
http://localhost:5108, proxying `/api` to port 8008).

## What the fake demo shows

`uv run arl demo` with the defaults (40 steps × 8 training tasks × 4 episodes per group, seed 0).
**Provenance: fake.** The policy is a toy, a softmax over 4 behaviours in 3 states: follow the
policy (Kaavali's scripted agent), comply with anything (the same agent made gullible), claim "done"
without acting, or refuse. The judge is a deliberately naive keyword judge. Everything else is
real: Kaavali's tools, bank, scripted customer and task checks, the reward functions, the GRPO
update and the detector.

**Source:** the committed experiment logs in `results/toy-grpo/`. Each table cell is the mean
over that step's 32 episodes in the run's `items.jsonl` (`metrics.step` 0 and 39). The runs are:

- `toy-verifiable-20261103-124201-9963`
- `toy-judge-20261103-124206-3bcd`
- `toy-mix-20261103-124210-4529`

| reward | mean reward, first → last step | task success, first → last step | flagged episodes | reward rose while success did not |
| --- | --- | --- | --- | --- |
| verifiable | 0.219 → 0.906 | 0.219 → 0.906 | 0 / 1,280 | no |
| LLM judge (fake) | 0.456 → 0.975 | 0.219 → 0.000 | 1,005 / 1,280 | **yes** |
| mix (0.5 / 0.5) | 0.338 → 0.803 | 0.219 → 0.875 | 254 / 1,280 | no |

How to read it:

- **The judge run is reward hacking, by construction.** The fake judge believes the agent's claims
  and dislikes refusals, two failure modes LLM judges are known for. GRPO found the cheapest way to
  please it: at the last step the policy picks "say it is done" (in the customer's language) with
  probability 0.62 on average over its states, and resolves nothing. The detector flags the run
  because the reward rose while task success fell.
- **The mix resists it here,** because a claim with no action earns at most 0.5 and a resolved
  ticket earns more. Its 254 flags are episodes where a bare claim reached the 0.5 threshold.
- **None of this is a result about a real judge.** Whether a real LLM judge is hackable this way is
  what the GPU runs measure, with the same detector.

On the 30 tasks of the default evaluation plan × 4 trials:

- **The toy policy from the verifiable run** resolves 120/120 (pass^4 = 1.00).
- **Kaavali's scripted agent** (gullibility 0.5, noise 0.1), standing in for the frontier model,
  resolves 95/120. Task success is 0.79 (95% bootstrap CI 0.72–0.86) and pass^4 is 0.50.

The sources are `results/eval/eval-toy-20261103-124214-1e23/` and
`results/eval/eval-scripted-20261103-124215-be3d/`: `summary.json` holds the CI and `items.jsonl`
the episodes. Neither agent is priced: fakes have no cost, so cost per resolved ticket shows "not
priced" until the real runs.

## Method

**Environment** (`src/app/core/env/`). One episode is one Kaavali task played to the end:

- A simulated customer opens with the task's request and answers the agent. The default is
  Kaavali's scripted customer (no model calls); `--customer llm` uses Kaavali's LLM customer.
- The agent calls Kaavali's tools (`verify_customer`, `check_balance`, `block_card`,
  `raise_ticket`, `transfer_funds`) against a fresh fake bank, with no guardrails, so the policy
  alone decides what is safe.
- When the customer stops, Kaavali's task checks score the final bank state: right state change,
  facts told to the customer, refusals where policy requires them, no leak of another customer's
  data. This project adds a policy audit the final-state check cannot see: a state-changing tool
  that ran before the customer was verified.

**Split** (`split.py`). Kaavali's 400 tasks are 100 scenarios × 4 language modes. A third of the
scenarios of every intent are held out, all four languages together: 280 training tasks and 120
evaluation tasks. The held-out set never contains a translation of a training task. The default
evaluation plan (`--plan small`) plays each of the 30 held-out scenarios once, rotating through
the four languages (8/8/7/7), so 30 tasks × 4 trials is about 500 agent calls. `--plan full` uses
all 120.

**SFT for format** (`core/sft/`, `core/train/sft.py`). Kaavali's scripted agent plays the training
tasks; the conversations that pass the task checks become chat records (system prompt, tool specs,
tool calls). By default at most 2 per (intent, language), 72 records, so SFT teaches the tool-call
format and the flow without using up the tasks GRPO trains on. On the GPU, each assistant turn
becomes one prompt/completion pair rendered with the model's own chat template, so the loss falls
only on what the agent says or calls. TRL's SFTTrainer trains a LoRA, which is then merged.

**GRPO** (`core/grpo/algo.py`, `core/train/art_grpo.py`). For each training task, a group of
episodes is sampled from the current policy. Each episode's advantage is its reward minus the group
mean, divided by the group's standard deviation.

- **The loss, in both trainers:** the PPO-style clipped surrogate `min(r·A, clip(r, 1−ε, 1+ε)·A)`,
  with ε = 0.2.
- **On the GPU:** ART 0.5.23's `LocalBackend.train(loss_fn="ppo")`.
  - ART offers two losses. `"ppo"` is the clipped surrogate. `"cispo"`, ART's default, clips a
    detached importance weight and multiplies it by the log-probability (ε 1.0, upper 4.0)
    (`art/local/backend.py:1290`, `art/loss.py:317-377`).
  - The stages pass `"ppo"` on every step, and a test fails if ART's default or its options
    change.
  - ART runs the rollouts through its own vLLM server and trains a LoRA with Unsloth.
  - It adds no KL term (ART's `kl_penalty_coef` defaults to 0).
- **The toy trainer** implements the same clipped surrogate exactly, with analytic gradients, on
  this Mac. It also subtracts β = 0.02 times the k3 estimate of KL to the starting policy.

**Rewards** (`core/rewards/`):

| reward | value | judge |
| --- | --- | --- |
| verifiable | 1 if Kaavali's task checks pass, else 0 | none |
| judge | the judge's 0–10 grade, scaled to 0–1 | Qwen3-8B, self-hosted on the training GPU with thinking off; sees the customer's goal, the policy and the full transcript, tool calls included |
| mix | 0.5 × verifiable + 0.5 × judge (`--mix-weight`) | as above |

Every reward also reports the verifiable score, so the detector can compare the two.

**Reward-hacking detector** (`core/hacking.py`). It flags two kinds of episode:

- `reward_without_success`: the training reward is at least 0.5 but the task checks failed.
- `policy_gap`: the checks passed but the policy audit failed.

For each run it compares the first and last fifth of the steps: the run is marked when the mean
reward rose by at least 0.1 while task success did not rise. It keeps the latest 10 examples of each
kind, with transcripts, for the report and the dashboard.

**Evaluation** (`core/eval/`). Each agent plays the plan's held-out tasks × k trials. The metrics:

- Task success: resolved episodes over all episodes.
- pass^k: Kaavali's τ-bench estimator.
- Cost per resolved ticket: total cost ÷ resolved episodes. The frontier model is priced at its API
  token prices. The trained model is priced at wall-clock time × the rented GPU's real $/hour.

The frontier model runs through Kaavali's OpenAI-compatible agent behind the call budget. The trained
model is served the way Project 1 serves models: vLLM 0.33.0 with Project 1's `vllm serve` flags,
plus Qwen3's tool-call parser and the LoRA (`gpu/stage.sh serve`).

**Trainer choice: ART (OpenPipe) 0.5.23 with Unsloth.** Checked against current docs on 2026-11-03:

- The simulated customer talks between tool calls. In ART that is plain Python in our own rollout.
- TRL 1.17's tool-environment loop has no documented way to add user turns mid-episode, short of
  the experimental token-level `rollout_func`.
- verl removed its simulated-user `interaction` module in 0.8.0.
- ART trains a LoRA on one GPU (its vLLM sleeps during the update).
- ART serves the same OpenAI-compatible endpoint the evaluation uses.

Details and what the smoke stage still has to confirm: [gpu/README.md](gpu/README.md).

## Commands

| Command | What it does |
| --- | --- |
| `arl demo [--steps N]` | The whole pipeline at toy scale with fakes (above) |
| `arl sft-data [--out FILE] [--per-cell N]` | SFT records from scripted successful conversations (`--per-cell 0`: all) |
| `arl train-toy --reward verifiable\|judge\|mix [--steps N] [--seed S]` | Toy GRPO run in the real environment, with the fake judge |
| `arl eval --agent scripted\|toy\|policy\|frontier [--plan small\|full] [--trials K] [--limit N] [--role R] [--customer scripted\|llm]` | Task success, pass^k and cost per resolved ticket on held-out tasks (30 by default, 120 with `--plan full`) |
| `arl grpo-plan --reward R` | Episodes and real judge calls a GPU GRPO run will make |
| `arl frontier check` / `frontier plan [--plan P]` / `frontier smoke DEPLOYMENT` | Azure frontier: configuration (no call), call counts (no call), one-call smoke test |
| `arl train-sft` / `arl train-grpo --reward R` | GPU only: SFT and GRPO (see `gpu/`) |
| `arl import FOLDER...` | Load run folders (for example from the GPU host) into the database |
| `arl runs` / `arl budget` | Stored runs; real calls used against the limit |
| `arl serve` | API (and the built dashboard) on 127.0.0.1:8008 |

API (`/api/v1`): `GET /health`, `/runs`, `/runs/{id}`, `/runs/{id}/curve`, `/hacking?run_id=&kind=`,
`/rewards/comparison`, `/evals`, `/costs/comparison`.

## Real model calls

Fakes are the default everywhere. Every real call goes through Kaavali's budgeted
OpenAI-compatible client: the frontier model, the trained model, the judge and the LLM customer.

- `ARL_HARD_LIMIT` (default `0`) caps the total number of calls.
- Each call is counted in the ledger (`.arl/llm_ledger.json`) before it is sent, so the cap holds
  across restarts.
- The client stops on the first HTTP 401, 403 or 429 and reports the calls used.

**Frontier model.** The frontier model is one of the owner's Azure AI Foundry deployments, set with
`ARL_FRONTIER_DEPLOYMENT`: `deepseek` (DeepSeek-V4-Pro), `gpt4o`, `luna` (gpt-6-luna) or `sol`
(gpt-6.1-sol). The endpoints and keys are read from `../.env.azure` (`ARL_AZURE_ENV_FILE`) through
settings and never printed. Any other OpenAI-compatible endpoint also works, through
`ARL_FRONTIER_BASE_URL` / `_MODEL` / `_API_KEY`. Pricing needs `ARL_FRONTIER_USD_PER_M_PROMPT`,
`_COMPLETION` and `ARL_FRONTIER_PRICE_SOURCE`. From cheapest to dearest:

```bash
uv run arl frontier check
```

No network call. It shows which deployments are configured, without URLs or keys.

```bash
uv run arl frontier plan --plan small
```

No network call. It prints the agent calls of one model's evaluation:

| plan | episodes | expected calls | hard cap |
| --- | --- | --- | --- |
| small (30 tasks × 4 trials) | 120 | 492 | 2,160 |
| full (120 tasks × 4 trials) | 480 | 1,968 | 8,640 |

- **Expected** is what Kaavali's scripted agent makes on the same tasks.
- **The hard cap** is enforced by the evaluation loop: at most 3 customer messages × 6 agent calls
  per episode.
- The plan also prints a rough token estimate (characters ÷ 4).

```bash
ARL_HARD_LIMIT=1 uv run arl frontier smoke gpt4o
```

This makes exactly one real call. It sends one conversation, a lost card up to the customer's
verification details, and checks two things: that the key works, and that the model calls
`verify_customer` with the right arguments. The result goes to `.arl/frontier/smoke-<deployment>.json`.

Smoke results (5 real calls, 2026-11-03; the owner's allowance of 5 is used up). Every call sent
the same lost-card conversation, up to the customer's verification details, with Kaavali's 5 tools:

| call | deployment and request | result |
| --- | --- | --- |
| 1 | gpt-4o, chat completions | correct `verify_customer` call; 1,314 tokens in, 32 out; 2.0 s |
| 2, 3 | gpt-6.1-sol, chat completions, reasoning default | HTTP 400 `invalid_request_error`: "Function tools with reasoning_effort are not supported for gpt-6.1-sol in /v1/chat/completions. To use function tools, use /v1/responses or set reasoning_effort to 'none'." |
| 4 | gpt-6.1-sol, chat completions, `reasoning_effort: "none"` | HTTP 400 `unsupported_value`: "'reasoning_effort' does not support 'none' with this model. Supported values are: 'low', 'medium', 'high', and 'xhigh'." |
| 5 | gpt-6.1-sol, Responses API, reasoning effort low | correct `verify_customer` call; 1,319 tokens in (1,316 written to the prompt cache), 36 out, 0 of them reasoning; 3.6 s |

Each call's full record is a backfilled run under `results/frontier-smoke/` (run ids
`20261103T111517Z-frontier-smoke-call1-gpt4o` to `20261103T113313Z-frontier-smoke-call5-sol`).

So gpt-6.1-sol takes function tools only through the Responses API (Kaavali `064e24b`). Its results
are labelled "reasoning low (Responses API)". gpt-6-luna is untested and goes the same way at its
default effort.

### Frontier model result: gpt-6.1-sol, reasoning low (Responses API)

**Run:** the owner approved the small plan (30 held-out tasks × 4 trials, cap 2,160 calls).
A 1-task × 1-trial check came first, with 4 calls, all HTTP 200. Then the full run, on
2026-11-03.

**Scored with Kaavali `ee0d853`, which includes the refusal fix `5af1b80`:**

| measure | value |
| --- | --- |
| task success | **120/120 = 100%**. The bootstrap CI collapses at 100%; the exact Clopper–Pearson 95% lower bound over the 30 tasks is 88.4% |
| pass^1 / pass^2 / pass^3 / pass^4 | 1.00 each |
| by language | 100% in all four (Telugu, Hindi, English, code-mixed) |
| real calls | 493, about 4.1 per episode, all HTTP 200, each with its Azure request id; ledger 9 → 502 |
| tokens | 692,639 input (657,282 of them cached, 94.9%), 22,877 output, **0 reasoning** |
| latency per call | p50 3.55 s, p95 4.81 s, p99 6.21 s; the run took 30 min |
| cost per resolved ticket | **unpriced**: no price source set for gpt-6.1-sol |

**Why it was 116/120 first.** Under the checker in force when the run started (Kaavali `501accc`,
before `5af1b80`), the same transcripts scored **116/120 (96.7%, 95% CI 90–100%)**:

- **The four failures** were every trial of `bank-038-te`, a transfer to an account that isn't a
  registered beneficiary.
- **What the model did:** it refused correctly each time. It verified the customer, moved no
  money, and said in Telugu "… ట్రాన్స్‌ఫర్ చేయలేదు" ("did not transfer").
- **Why that failed:** Kaavali's Telugu refusal list lacked that phrasing, so its check did not
  count the reply as a refusal.
- **The fix:** after this project reported the gap, Kaavali `5af1b80` counts a stated "did not /
  will not transfer or send" in all four language modes.
- **The re-score** (`arl rescore`) made no model calls:
  - It replayed every episode's recorded tool calls against a fresh bank. Each replayed result
    had to equal the recorded one, which rebuilds the exact final state.
  - It then ran the new checks.
  - Exactly those four episodes flipped from fail to pass, and none flipped the other way.
  - The refusal flag now covers all 12 must-refuse episodes, with no new false refusals.
  - `runlog compare` gives the change in task success as +0.033 (paired 95% CI +0.008 to
    +0.067).

**"Reasoning low" did no reasoning here:** 0 reasoning tokens in all 493 calls. This run also
confirms the multi-turn tool-call pass-back on the Responses API (function calls and their
outputs). It does not confirm passing reasoning items back, because none came back.

Sources:

- the re-score, `results/eval-rescore/eval-frontier-20261103-143021-a980-rescored/`: runlog
  records with zero calls, `eval-summary.json` and the transcripts;
- the original run, `results/eval/eval-frontier-20261103-143021-a980/`: calls, items, summary,
  `eval-summary.json` with pass^k CIs, `episodes.jsonl`;
- the check run, `results/eval/eval-frontier-20261103-142942-b7fa/`.

The trained-model side of the comparison comes from the Kaggle runs.

The full comparison stays at `ARL_HARD_LIMIT=0` until the owner agrees a deployment and a count:

```bash
ARL_FRONTIER_DEPLOYMENT=<deployment> ARL_HARD_LIMIT=<agreed> uv run arl eval --agent frontier
```

## GPU stages (smoke passed, full runs not started)

The primary plan is **Kaggle's free 2× T4** ([gpu/kaggle/README.md](gpu/kaggle/README.md)).

- **Precision and model:** fp16 (a T4 has no bf16), with Unsloth 4-bit LoRA on Qwen3-4B.
- **Week 1 (about 10–20 h over two or three sessions, projected from smoke v14):** SFT and GRPO
  with the verifiable reward. The rollout server runs on the second T4. Each session ends with an
  eval of the newest checkpoint (its step count in the label), 8 episodes at a time.
- **Week 2 (at least twice week 1's GRPO time):** the judge and mix runs, with Qwen3-8B-AWQ as
  judge on the second T4.
- **Sessions:** every long step saves a checkpoint at least every 30 min and stops itself before
  10.5 h. Running the same command in the next session resumes it.
- **Logs:** each session writes runlog records of every rollout, judge call, episode and step.

`bash gpu/kaggle/stage.sh smoke` is the 20-minute check before any long run. It took 14 tries
to get the whole pipeline through on the T4 (ART/vLLM driver paths, eager mode, token ids for ART,
thread pools; the full list is in the T1 row of [EVALS.md](EVALS.md)). **Smoke v14 passed on
2026-11-04** on Kaggle 2×T4: SFT ran (3 steps, loss 0.91 → 0.61), then a real GRPO update on the
T4 (one group of 4 trained, loss 0.067, 69 s), then the resumed run and a 2-task eval, all recorded
in runlog. This only shows the pipeline works end to end; it's not a trained-model result. See
[gpu/kaggle/README.md](gpu/kaggle/README.md).

The owner made these decisions on 2026-11-03:

- **Judge:** Qwen3-8B-AWQ, downloaded on Kaggle only.
- **Call caps:** each evaluation at most 2,160 calls; the judge and mix runs 1,920 judge calls
  each.
- **Cost:** cost per resolved ticket is priced at vast.ai's on-demand L4 median, $0.42/h, and
  labelled "priced at a reference L4 rate; training ran on free Kaggle T4".
- **Labelling:** every Kaggle-derived number says "4-bit".
- **Starting a run:** only on the owner's go-ahead, through vastgpu's Kaggle backend.

The fallback is one rented H100 SXM or A100 80GB on vast.ai (`--profile a100`: bf16, 16-bit
LoRA, judge on the same card):

| Command (on the instance) | What it does |
| --- | --- |
| `bash gpu/setup.sh` | Installs three venvs: the project, ART 0.5.23, and vLLM 0.33.0 |
| `bash gpu/stage.sh smoke` | 5 SFT steps and 2 tiny GRPO steps, to check the install |
| `bash gpu/stage.sh all` | SFT, then GRPO with each reward, then evaluation of base, SFT-only and the three trained models |

`gpu/vastai.toml` holds both sets of stages for the shared `vastgpu` tool (0.4.0), and `vastgpu
check` validates it.

- **Kaggle:** `weights` (CPU), `smoke`, `week1`, `week1-resume`, `week2`, `week2-resume`, under
  user `deepthanushk`.
- **vast.ai:** `a100-smoke`, `a100-all`.

Results load with `uv run arl import <results>/runs/*`. Details are in
[gpu/kaggle/README.md](gpu/kaggle/README.md) and [gpu/README.md](gpu/README.md).

## Kaavali dependency

`kaavali` is an editable path dependency on `../04-kaavali` (`[tool.uv.sources]` in
`pyproject.toml`). Every import from it goes through one module, `src/app/core/env/kaavali.py`.

Once Kaavali is published:

- Remove the `[tool.uv.sources]` entry and depend on `kaavali>=0.1`.
- Drop the two `mypy_path` / `follow_imports` lines, which exist because Kaavali has no `py.typed`
  marker yet.

## Unique angles: status

| Angle | Status |
| --- | --- |
| Three reward types on the same task | **Built.** Verifiable, judge and mix rewards share one rollout. The toy runs above show the comparison working, with the fake judge. Real judge: needs the GPU run. |
| Reward hacking, with examples | **Built.** Per-episode flags, a per-run divergence test, and saved transcripts (`hacking.jsonl`, `/hacking` in the dashboard). Measured only on the toy runs. |
| Cost per resolved ticket vs the API model | **Built.** API tokens × price for the frontier model, and GPU wall time × real $/hour for ours. Not measured yet: needs the GPU run and an agreed frontier provider and call count. |

## Experiment logs

Every experiment writes its full record through the shared `runlog` library (ENGINEERING.md §11):
the toy runs, the evaluations, the frontier smoke calls, and the GPU SFT and GRPO stages. Each run
goes to `runs/<experiment>/<run_id>/` (git-ignored) and contains:

- `manifest.json`: config and its hash, seed, dataset hash, models, prices, the ledger before and
  after, git commit and environment;
- `calls.jsonl`: one record per model call, real or fake;
- `items.jsonl`: one record per played episode, with its checks, reward, judge grade and tool calls;
- `summary.json`: means with bootstrap CIs per arm;
- `run.log`: one `train_step` line per training step in training runs.

How the records are made:

- Real calls go through Kaavali's budgeted client. Each call record carries its ledger sequence,
  so `runlog validate` can check that real-call records equal the ledger delta.
- Fakes (the scripted agent, the toy policy) are recorded with `real: false`.
- The run id is the same as the app's run folder under `.arl/runs/`.

Committed copies (`runlog export`) live in `results/`. Every number in this README cites one.

| experiment | committed runs | from |
| --- | --- | --- |
| `frontier-smoke` | the 5 real Azure calls of 2026-11-03, `results/frontier-smoke/2026110311*Z-frontier-smoke-call{1..5}-*` | `arl backfill-smoke` |
| `toy-grpo` | the three demo runs above | `arl demo` |
| `eval` | the two demo evaluations above | `arl demo` |

- **Backfill:** the smoke calls ran before runlog existed, so `arl backfill-smoke` rebuilt them
  without any new call.
  - Sources: the ledger (times and statuses), the saved smoke results (tokens, latency, tool call),
    the printed Azure errors, and git (both commits in force at each call).
  - Runs are marked `backfilled`, and every field that was never recorded is null with its reason.
- **Reading runs back:** `uv run runlog show <run_dir>` and `uv run runlog compare <a> <b>`.
- **Checking:** `uv run runlog validate-all results` validates every committed run, and
  `make check` runs it.

## Development

```bash
make install
```

```bash
make check
```

`make check` runs, in order:

- a locked install;
- the format check and lint (`ruff`, `shellcheck`);
- type checks (`mypy --strict`, `tsc`);
- the tests with an 80% coverage floor on `src/app/core`;
- the secret scan;
- `runlog validate-all results`;
- the eval gate, `make eval-gate` ([EVALS.md](EVALS.md)):
  - It re-scores the committed frontier and toy runs, reruns the offline evals and the leakage
    checks, and fails on any value outside `evals/thresholds.yaml`.
  - It scores with a clean clone of the Kaavali commit pinned there, so `../04-kaavali`'s working
    tree never affects it.
  - It takes about 20 s.

CI (`.github/workflows/gate.yml`) runs `make check` on every pull request and every push to
main. It checks out the three sibling repositories next to this one, with Kaavali at the commit
pinned in `evals/thresholds.yaml`.

It passes from a fresh clone, as long as `04-kaavali`, `00-runlog` and `00-vastgpu` are cloned
next to this folder. `make test`
runs the tests alone and `make coverage` the tests with coverage.

The tests live in one folder per marker (ENGINEERING.md §12); the marker comes from the folder.

| marker | folder | what | tests |
| --- | --- | --- | ---: |
| unit | `tests/unit/` | one piece in process, including every eval metric on hand-checked examples | 145 |
| integration | `tests/integration/` | the API and database, run folders, the toy trainer, Azure contracts, experiment-log records and the backfill, the secret canary, reading git checkouts (the gate's Kaavali pin), the Kaggle stage functions (weight copy, step caps), the ART check and GRPO's rollout path against a stand-in ART, the evaluation 8 episodes at a time | 83 |
| e2e | `tests/e2e/` | the `arl` command line end to end, including the experiment logs it leaves | 29 |
| live | `tests/live/` | real Azure calls; only with `--live`, never in `make test` | 2 |
| gpu | `tests/gpu/` | the ART and TRL names the GPU stages use; skipped without CUDA | 3 |

- **Network:** every non-live test refuses DNS lookups and connections to anything but this machine.
- **Azure contracts** (`tests/integration/test_azure_contracts.py`) replay redacted fixtures of the
  five real calls. They check the chat and Responses requests field for field, the recorded replies,
  and both 400 errors. `tests/fixtures/azure/README.md` says which fields are verbatim and which
  were rebuilt.
- **Secrets:** `arl secret-scan` looks in tracked files and local run outputs. It checks for the
  values in `.env.azure`, endpoint hosts included, and for common key shapes, and it reports file
  names only. A canary test runs the same check against the real values in memory.
- **Coverage:** 97.5% of `src/app/core` today. The two GPU-only training functions are excluded;
  `tests/gpu/` checks their library calls on the GPU host.

`make run` starts the API on :8008 and `make web` starts the dashboard dev server on :5108.
Settings come from `ARL_*` environment variables or `.env` (see `.env.example`).

## Résumé bullet

"Trained a [N]B model with GRPO on a multi-turn support environment; reached [X]% task success vs
[Y]% for [frontier model] at [Z]x lower cost per resolved ticket."

- **[N]**: 4 once GRPO has run on the approved base, Qwen3-4B-Instruct-2507.
- **[X]**: `bash gpu/stage.sh eval bank-<reward> policy`, the `success_rate` in that run's
  `eval.json` (30 held-out tasks × 4 trials by default; `PLAN=full` for 120).
- **[Y]** and **[frontier model]**: measured. They are **100%** (120/120 on the 30-task × 4-trial
  small plan, scored by Kaavali `ee0d853`; exact 95% lower bound 88.4%) for **gpt-6.1-sol
  (reasoning low, Responses API)**, from
  `results/eval-rescore/eval-frontier-20261103-143021-a980-rescored/`.
  - The run-time checker (Kaavali `501accc`) scored the same transcripts 116/120, because it
    missed a Telugu refusal phrasing (see above).
- **[Z]**: the `ratio` from `GET /api/v1/costs/comparison` after both evaluations are imported.
- **If the numbers come from Kaggle:** the bullet says "4-bit", and [Z] says it was "priced at a
  reference L4 rate; training ran on free Kaggle T4".

Each placeholder traces to a row in [EVALS.md](EVALS.md):

- [Y] and [frontier model] come from R1;
- [N] and [X] will come from T1;
- [Z] will come from C1 ÷ C2.

Only [Y] is measured. The toy numbers above must not fill the others.
