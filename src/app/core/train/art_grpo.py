"""GRPO on the real model with ART (OpenPipe ART 0.5.23 + Unsloth LoRA) on one GPU.

ART serves the current LoRA through its own vLLM (OpenAI-compatible, hermes tool parser) and
trains on groups of trajectories. Our rollout is the same environment the toy run and the
evaluation use: Kaavali's scripted customer and tools, played to the end by `RecordingAgent`,
scored by one of the three rewards and watched by the hacking detector. Episodes run in their own
threads (the environment is synchronous; see `episode_pool`); bookkeeping stays on the event loop.

GPU only: `art` and `openai` come from gpu/setup.sh. The pure parts (config and its call
counts) are tested on the Mac.
"""

import asyncio
import contextvars
import random
import shutil
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field
from runlog import Api

from app.core.env.environment import run_episode
from app.core.env.kaavali import Agent, Provenance, Task, tool_specs
from app.core.hacking import HackingDetector
from app.core.rewards.judge import Judge
from app.core.rewards.reward import make_reward
from app.core.run_files import RUN_FILE, read_run, write_run
from app.core.runlog_io import (
    LoggedAgent,
    Recorder,
    add_episode,
    episode_item,
    log_event,
    log_step,
)
from app.core.train.art_agent import (
    LoopCompletions,
    RecordingAgent,
    messages_and_choices,
    openai_tools,
)
from app.core.train.art_env import prepare_art_server_env
from app.core.train.session import SessionClock
from app.schemas.reward import RewardKind
from app.schemas.run import CurvePoint, RunKind, RunSummary

ART_VERSION = "openpipe-art 0.5.23"
# ART's `LocalBackend.train` offers loss_fn "cispo" (its default: a clipped, detached
# importance weight times the log-prob, eps 1.0 and 4.0) and "ppo" (the clipped surrogate
# -min(r*A, clip(r, 1-eps, 1+eps)*A), eps 0.2): art/local/backend.py:1290, art/loss.py:317-377.
# This project's GRPO is the clipped surrogate, so "ppo" is passed explicitly every time.
LOSS_FN: Literal["ppo"] = "ppo"
# What ART 0.5.23's `train` reports about the update itself, logged with every step. ART skips
# the update when every group had one reward (no advantage): it prints "Skipping tuning" and
# reports 0 trainable groups (local/backend.py:1603-1630). Both of the twelfth smoke's steps did.
UPDATE_METRICS = {
    "trainable_groups": "data/step_num_groups_trainable",  # metrics_taxonomy.py:94
    "train_loss": "loss/train",  # unsloth/service.py:732
    "train_seconds": "time/step_backend_train_s",  # _backend_training.py:137-139
}
# ART waits up to 20 s per service it closes (local/backend.py:31, utils/lifecycle.py:15).
CLOSE_SECONDS = 120.0


class ArtGRPOConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reward: RewardKind
    base_model: str = "gpu/results/sft/merged"  # the SFT output (or a Hugging Face model id)
    project: str = "arl-bank"
    steps: Annotated[int, Field(gt=0)] = 40
    tasks_per_step: Annotated[int, Field(gt=0)] = 8
    group_size: Annotated[int, Field(ge=2)] = 6
    learning_rate: Annotated[float, Field(gt=0)] = 5e-6  # ART's default
    temperature: Annotated[float, Field(gt=0)] = 1.0
    max_tokens: Annotated[int, Field(gt=0)] = 512
    mix_weight: Annotated[float, Field(ge=0, le=1)] = 0.5
    hacking_threshold: Annotated[float, Field(ge=0, le=1)] = 0.5
    # Share of GPU memory for ART's vLLM; the rest is left for training (and a judge, if any).
    gpu_memory_utilization: Annotated[float, Field(gt=0, le=0.95)] = 0.50
    # vLLM without torch.compile or CUDA graphs. On Kaggle's T4 the compile path loads
    # tilelang's CUDA-runtime stub through flashinfer and the engine cannot start (the seventh
    # smoke); eager mode never reaches it (vLLM 0.25.1 config/vllm.py:1095-1101).
    enforce_eager: bool = False
    # Unsloth 4-bit base (16 GB cards such as Kaggle's T4). ART loads 4-bit by default, so the
    # 80 GB profile turns it off explicitly.
    load_in_4bit: bool = False
    # fp16 on cards without bf16 (T4): vLLM's dtype "half" and the trainer's fp16; "auto" leaves
    # both to ART, which picks bf16 where the card has it.
    precision: Literal["auto", "fp16"] = "auto"
    keep_checkpoints: Annotated[int, Field(ge=2)] = 3  # the newest N; ART keeps all otherwise
    max_seq_length: Annotated[int, Field(gt=0)] = 8192
    # shared: ART's vLLM sleeps on the training GPU during each update (one GPU);
    # dedicated: training on GPU 0, the rollout server on GPU 1 (two GPUs, e.g. Kaggle's 2x T4).
    gpu_mode: Literal["shared", "dedicated"] = "shared"
    loss_fn: Literal["ppo"] = LOSS_FN  # recorded with the run; see LOSS_FN
    seed: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def model_name(self) -> str:
        return f"bank-{self.reward.value}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def episodes(self) -> int:
        return self.steps * self.tasks_per_step * self.group_size

    @computed_field  # type: ignore[prop-decorator]
    @property
    def judge_calls(self) -> int:
        """Real judge calls this run makes: one per episode unless the reward is verifiable."""
        return 0 if self.reward is RewardKind.VERIFIABLE else self.episodes


def internal_config(config: ArtGRPOConfig) -> dict[str, Any]:
    """ART's `InternalModelConfig` for this run (field names from ART 0.5.23; the gpu tests check
    them on the GPU host before a long run)."""
    engine: dict[str, Any] = {
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "max_model_len": config.max_seq_length,  # else vLLM sizes for the model's full context
    }
    if config.enforce_eager:  # an ART engine argument (art/dev/engine.py:54)
        engine["enforce_eager"] = True
    internal: dict[str, Any] = {
        "init_args": {"load_in_4bit": config.load_in_4bit, "max_seq_length": config.max_seq_length},
        "engine_args": engine,
    }
    if config.precision == "fp16":
        engine["dtype"] = "half"
        internal["trainer_args"] = {"fp16": True, "bf16": False}
    if config.gpu_mode == "dedicated":  # sleep mode is off there; vLLM gets GPU 1 alone
        internal |= {"trainer_gpu_ids": [0], "inference_gpu_ids": [1]}
    return internal


def art_path(folder: Path) -> str:
    """ART's backend folder, absolute. ART runs its vLLM server in its runtime's own folder
    (art/vllm_runtime.py:591-596, `_vllm_runtime_subprocess_cwd`) and hands it paths under this
    one (LoRA checkpoints, logs), so a relative folder does not resolve there: the tenth smoke's
    "No adapter found for gpu/results-kaggle-smoke/...". Kaggle's results folders are relative."""
    return str(folder.resolve())


def model_source(base_model: str) -> str:
    """A local model folder made absolute, for the same reason; a Hugging Face id unchanged."""
    local = Path(base_model)
    return str(local.resolve()) if local.exists() else base_model


def trainable_model_kwargs(
    config: ArtGRPOConfig, run_name: str, *, name: str | None = None
) -> dict[str, Any]:
    """`art.TrainableModel` arguments (the internal config is added on the GPU).

    ART 0.5.23 requires `run_name` and keeps the run's checkpoints under it
    (`<art>/<project>/models/<run_name>/checkpoints/<step>`; art/model.py:1504-1511,
    art/utils/output_dirs.py:21,33); `name` is only the alias the inference server answers to.
    The third Kaggle smoke stopped here without it.
    """
    return {
        "name": name or config.model_name,
        "run_name": run_name,
        "project": config.project,
        "base_model": model_source(config.base_model),
    }


def train_kwargs(config: ArtGRPOConfig) -> dict[str, Any]:
    """`LocalBackend.train` keyword arguments for one GRPO step."""
    return {"learning_rate": config.learning_rate, "loss_fn": config.loss_fn}


def eval_run_name(run_id: str, *, baseline: bool) -> str:
    """The ART run an evaluation registers: the GRPO run itself (its newest checkpoint), or a
    run with no checkpoints on the same base, i.e. the SFT-only model."""
    return f"{run_id}-baseline" if baseline else run_id


async def close_backend(backend: Any, seconds: float = CLOSE_SECONDS) -> str | None:
    """Stop ART's backend (its vLLM server and trainer processes), within `seconds`.

    Called on the way out of every run, failed or not. In the eleventh smoke ART raised in
    `backend.train`, nothing closed the backend, and the process waited on ART's threads until
    the step's time limit (834 s). Never raises, so the run's own error is the one reported;
    returns what went wrong, if anything."""
    try:
        await asyncio.wait_for(backend.close(), seconds)
    except Exception as exc:  # TimeoutError included
        problem = f"ART backend close failed: {type(exc).__name__}: {exc}"
        print(problem, file=sys.stderr)
        return problem
    return None


def update_fields(metrics: Any) -> dict[str, float | None]:
    """The update's own numbers from ART's step metrics (None where ART gave none)."""
    found = metrics if isinstance(metrics, dict) else {}
    return {name: found.get(key) for name, key in UPDATE_METRICS.items()}


def episode_pool(config: ArtGRPOConfig) -> ThreadPoolExecutor:
    """Threads for one step's episodes, all at once, apart from the event loop's own pool.

    An episode thread waits on the event loop for ART's client (art_agent.LoopCompletions), and
    that client opens its connections with a DNS lookup on the loop's default thread pool
    (asyncio's getaddrinfo). That pool has min(32, CPUs + 4) threads: 8 on Kaggle's 4 CPUs, and
    ART holds one for as long as its vLLM server runs (`asyncio.to_thread(process.wait)`,
    art/utils/lifecycle.py:207-208). In the thirteenth smoke 7 episodes took the other 7 and
    waited for the loop, which waited for a thread: no request reached vLLM in 13.6 min. So
    episodes never run on that pool."""
    return ThreadPoolExecutor(
        max_workers=config.tasks_per_step * config.group_size, thread_name_prefix="arl-episode"
    )


async def in_thread[T](pool: ThreadPoolExecutor, work: Callable[[], T]) -> T:
    """`work` on `pool`, in a copy of this task's context, as `asyncio.to_thread` would do.

    The runlog's current episode (`runlog_io.CURRENT_ITEM`) is a context variable, and
    `run_in_executor` alone does not carry it into the thread: the fourteenth smoke's 74 rollout
    call records lost their episode ids."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(pool, context.run, work)


def prune_checkpoints(art_dir: Path, keep: int) -> list[Path]:
    """Delete all but the newest `keep` ART checkpoint folders (`.../checkpoints/<NNNN>`).

    Resuming needs only the newest; keeping a few guards against a half-written one. Returns
    what was deleted.
    """
    folders = sorted(p for p in art_dir.glob("*/models/*/checkpoints/*") if p.name.isdigit())
    doomed = folders[:-keep] if len(folders) > keep else []
    for folder in doomed:
        shutil.rmtree(folder)
    return doomed


def step_batch(tasks: Sequence[Task], seed: int, step: int, k: int) -> list[Task]:
    """The tasks of one step, from (seed, step) alone, so a resumed run samples exactly what an
    uninterrupted run would have."""
    return random.Random(f"{seed}:{step}").sample(list(tasks), min(k, len(tasks)))


def resume_state(
    folder: Path, completed_steps: int, threshold: float
) -> tuple[list[CurvePoint], HackingDetector]:
    """The curve and detector of the steps a stopped run finished (empty for a new run).

    `completed_steps` is ART's count of finished updates; points past it are dropped.
    """
    detector = HackingDetector(threshold=threshold)
    if completed_steps == 0 or not (folder / RUN_FILE).is_file():
        return [], detector
    files = read_run(folder)
    curve = [p for p in files.curve if p.step < completed_steps]
    if files.summary.hacking is not None:
        detector.restore(files.summary.hacking, files.hacking)
    return curve, detector


def _point(step: int, rows: list[tuple[float, float, float, float | None, bool]]) -> CurvePoint:
    """Means over one step's episodes: (reward, passed, verifiable, judge, flagged) rows."""
    judged = [j for _, _, _, j, _ in rows if j is not None]
    return CurvePoint(
        step=step,
        episodes=len(rows),
        mean_reward=fmean(r[0] for r in rows),
        success_rate=fmean(r[1] for r in rows),
        verifiable_mean=fmean(r[2] for r in rows),
        judge_mean=fmean(judged) if judged else None,
        hacking_rate=sum(r[4] for r in rows) / len(rows),
    )


async def train_grpo(  # pragma: no cover - needs a GPU and ART
    config: ArtGRPOConfig,
    tasks: list[Task],
    judge: Judge,
    run_id: str,
    runs_dir: Path,
    clock: SessionClock,
    recorder: Recorder | None = None,
) -> RunSummary:
    """Train, or resume a stopped run with the same `run_id` from ART's last checkpoint.

    ART saves a LoRA checkpoint after every update. Before each step the session clock decides
    whether one more fits before the session limit; if not, the run folder says where it
    stopped and the next session resumes it. With a recorder: every rollout step and judge call
    is a call record, every episode an item (`s<step>/<task>/g<n>`), every step a `train_step`
    line in the run log (with its duration)."""
    drivers = prepare_art_server_env()  # before ART starts its rollout server; see art_env.py
    import art
    from art.local import LocalBackend

    if recorder is not None:
        log_event(recorder, "info", "art_driver_env", drivers.model_dump())
    folder = runs_dir / run_id
    backend = LocalBackend(path=art_path(folder / "art"))
    episodes = episode_pool(config)
    try:
        model = art.TrainableModel(
            **trainable_model_kwargs(config, run_id),
            _internal_config=art.dev.InternalModelConfig(**internal_config(config)),
        )
        await model.register(backend)
        reward_fn = make_reward(config.reward, judge, config.mix_weight)
        first_step = await model.get_step()
        curve, detector = resume_state(folder, first_step, config.hacking_threshold)
        started = datetime.now(UTC)
        if recorder is not None and first_step:
            recorder.run.log("info", "resumed", step=first_step, curve_points=len(curve))

        def summary(notes: str) -> RunSummary:
            return RunSummary(
                id=run_id,
                kind=RunKind.GRPO,
                provenance=Provenance.REAL,
                created_at=started,
                model=config.base_model,
                trainer=f"{ART_VERSION} (GRPO, loss_fn {config.loss_fn}, LoRA"
                + (" on a 4-bit base, fp16)" if config.load_in_4bit else ")"),
                reward_kind=config.reward,
                config={**config.model_dump(mode="json"), "judge": judge.name},
                final=curve[-1] if curve else None,
                hacking=detector.summarize(curve),
                notes=notes,
            )

        Row = tuple[float, float, float, float | None, bool]

        async def rollout(task: Task, trial: int, step: int, rows: list[Row]) -> Any:
            # ART's own client, so each Choice carries the token ids ART trains on (art_agent.py)
            completions = LoopCompletions(
                model.openai_client().chat.completions, asyncio.get_running_loop()
            )
            agent = RecordingAgent(
                completions,
                model.get_inference_name(),
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                require_token_ids=True,
            )
            player: Agent = agent
            if recorder is not None:
                player = LoggedAgent(
                    agent, recorder, provider="art-vllm", deployment=agent.name, api=Api.CHAT
                )
            item_id = f"s{step:03d}/{task.id}/g{trial}"
            with episode_item(item_id, config.reward.value):
                episode = await in_thread(episodes, partial(run_episode, task, player, trial=trial))
                reward = await in_thread(episodes, partial(reward_fn.score, task, episode))
            flagged = detector.observe(step, task, episode, reward) is not None
            if recorder is not None:
                add_episode(
                    recorder,
                    item_id=item_id,
                    arm=config.reward.value,
                    task=task,
                    episode=episode,
                    reward=reward,
                    extra={"flagged": flagged, "step": step},
                )
            passed = float(episode.checks.passed)
            rows.append((reward.total, passed, reward.verifiable, reward.judge, flagged))
            trajectory = art.Trajectory(
                messages_and_choices=messages_and_choices(episode, agent.choices),
                tools=openai_tools(tool_specs()),
                reward=reward.total,
                metrics={
                    "verifiable": reward.verifiable,
                    "judge": -1.0 if reward.judge is None else reward.judge,
                    "passed": passed,
                    "flagged": float(flagged),
                },
            )
            return trajectory.finish()

        for step in range(first_step, config.steps):
            if clock.should_stop():
                note = f"stopped before step {step} for the session limit; rerun to resume"
                write_run(folder, summary(note), curve, detector.examples())
                if recorder is not None:
                    recorder.run.log("warning", "session_limit", step=step)
                return summary(note)
            step_started = clock.clock()
            rows: list[Row] = []
            batch = step_batch(tasks, config.seed, step, config.tasks_per_step)
            groups = await art.gather_trajectory_groups(
                [
                    art.TrajectoryGroup(
                        rollout(task, g, step, rows) for g in range(config.group_size)
                    )
                    for task in batch
                ]
            )
            result = await backend.train(model, groups, **train_kwargs(config))
            await model.log(groups, metrics=result.metrics, step=result.step, split="train")
            kl = result.metrics.get("kl") if isinstance(result.metrics, dict) else None
            curve.append(_point(step, rows).model_copy(update={"kl": kl}))
            clock.record_step(clock.clock() - step_started)
            prune_checkpoints(folder / "art", config.keep_checkpoints)
            if recorder is not None:
                log_step(
                    recorder,
                    curve[-1],
                    step_seconds=clock.step_seconds[-1],
                    **update_fields(result.metrics),
                )
            # Rewrite the run folder every step, so a stopped instance still leaves results.
            write_run(
                folder, summary(f"step {step + 1} of {config.steps}"), curve, detector.examples()
            )

        final = summary(f"finished {config.steps} steps; LoRA checkpoints under {folder / 'art'}")
        write_run(folder, final, curve, detector.examples())
        return final
    finally:
        episodes.shutdown(wait=False, cancel_futures=True)
        await close_backend(backend)
