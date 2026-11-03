"""GRPO on the real model with ART (OpenPipe ART 0.5.23 + Unsloth LoRA) on one GPU.

ART serves the current LoRA through its own vLLM (OpenAI-compatible, hermes tool parser) and
trains on groups of trajectories. Our rollout is the same environment the toy run and the
evaluation use: Kaavali's scripted customer and tools, played to the end by `RecordingAgent`,
scored by one of the three rewards and watched by the hacking detector. Episodes run in threads
(the environment is synchronous); bookkeeping stays on the event loop.

GPU only: `art` and `openai` come from gpu/setup.sh. The pure parts (config and its call
counts) are tested on the Mac.
"""

import asyncio
import random
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, computed_field
from runlog import Api

from app.core.env.environment import run_episode
from app.core.env.kaavali import Agent, Provenance, Task, tool_specs
from app.core.hacking import HackingDetector
from app.core.rewards.judge import Judge
from app.core.rewards.reward import make_reward
from app.core.run_files import write_run
from app.core.runlog_io import LoggedAgent, Recorder, add_episode, episode_item, log_step
from app.core.train.art_agent import RecordingAgent, messages_and_choices, openai_tools
from app.schemas.reward import RewardKind
from app.schemas.run import CurvePoint, RunKind, RunSummary

ART_VERSION = "openpipe-art 0.5.23"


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
    # Share of GPU memory for ART's vLLM; the rest is left for the judge's vLLM.
    gpu_memory_utilization: Annotated[float, Field(gt=0, le=0.95)] = 0.50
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
    recorder: Recorder | None = None,
) -> RunSummary:
    """With a recorder: every rollout step and judge call is a call record, every episode an
    item (`s<step>/<task>/g<n>`), every training step a `train_step` line in the run log."""
    import art
    from art.local import LocalBackend
    from openai import OpenAI

    folder = runs_dir / run_id
    backend = LocalBackend(path=str(folder / "art"))
    model = art.TrainableModel(
        name=config.model_name,
        project=config.project,
        base_model=config.base_model,
        _internal_config=art.dev.InternalModelConfig(
            engine_args={"gpu_memory_utilization": config.gpu_memory_utilization}
        ),
    )
    await model.register(backend)
    server = model.openai_client()
    completions = OpenAI(base_url=str(server.base_url), api_key=server.api_key).chat.completions
    reward_fn = make_reward(config.reward, judge, config.mix_weight)
    detector = HackingDetector(threshold=config.hacking_threshold)
    rng = random.Random(config.seed)
    curve: list[CurvePoint] = []
    started = datetime.now(UTC)

    def summary(notes: str) -> RunSummary:
        return RunSummary(
            id=run_id,
            kind=RunKind.GRPO,
            provenance=Provenance.REAL,
            created_at=started,
            model=config.base_model,
            trainer=f"{ART_VERSION} (GRPO, LoRA)",
            reward_kind=config.reward,
            config={**config.model_dump(mode="json"), "judge": judge.name},
            final=curve[-1] if curve else None,
            hacking=detector.summarize(curve),
            notes=notes,
        )

    Row = tuple[float, float, float, float | None, bool]

    async def rollout(task: Task, trial: int, step: int, rows: list[Row]) -> Any:
        agent = RecordingAgent(
            completions,
            model.get_inference_name(),
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        player: Agent = agent
        if recorder is not None:
            player = LoggedAgent(
                agent, recorder, provider="art-vllm", deployment=agent.name, api=Api.CHAT
            )
        item_id = f"s{step:03d}/{task.id}/g{trial}"
        with episode_item(item_id, config.reward.value):
            episode = await asyncio.to_thread(run_episode, task, player, trial=trial)
            reward = await asyncio.to_thread(reward_fn.score, task, episode)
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

    for step in range(await model.get_step(), config.steps):
        rows: list[Row] = []
        batch = rng.sample(tasks, min(config.tasks_per_step, len(tasks)))
        groups = await art.gather_trajectory_groups(
            [
                art.TrajectoryGroup(rollout(task, g, step, rows) for g in range(config.group_size))
                for task in batch
            ]
        )
        result = await backend.train(model, groups, learning_rate=config.learning_rate)
        await model.log(groups, metrics=result.metrics, step=result.step, split="train")
        kl = result.metrics.get("kl") if isinstance(result.metrics, dict) else None
        curve.append(_point(step, rows).model_copy(update={"kl": kl}))
        if recorder is not None:
            log_step(recorder, curve[-1])
        # Rewrite the run folder every step, so a stopped instance still leaves results.
        write_run(folder, summary(f"step {step + 1} of {config.steps}"), curve, detector.examples())

    final = summary(f"finished {config.steps} steps; LoRA checkpoints under {folder / 'art'}")
    write_run(folder, final, curve, detector.examples())
    return final
