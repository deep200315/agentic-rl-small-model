"""GRPO on the toy policy, on this Mac: the same loop the GPU trainer runs, at toy scale.

Each step samples `tasks_per_step` training tasks, plays `group_size` episodes of each with the
current policy, scores them with the chosen reward, turns rewards into group-relative
advantages and takes `epochs` steps on the PPO-style clipped surrogate (eps 0.2, the loss the GPU
trainer gets from ART with `loss_fn="ppo"`) with a k3 KL penalty to the starting policy (the GPU
run has none). The hacking detector watches every episode.
"""

import random
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import fmean
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.environment import run_episode
from app.core.env.kaavali import Agent, Provenance, Task
from app.core.grpo.algo import Sample, SoftmaxTable, group_advantages, grpo_update
from app.core.grpo.toy import ToyAgent, new_policy
from app.core.hacking import HackingDetector
from app.core.rewards.judge import Judge
from app.core.rewards.reward import make_reward
from app.core.runlog_io import LoggedAgent, Recorder, add_episode, episode_item, log_step
from app.schemas.reward import RewardKind
from app.schemas.run import CurvePoint, HackingExample, RunKind, RunSummary

TOY_MODEL = "toy softmax table (3 states x 4 behaviours)"
TOY_TRAINER = "toy GRPO (src/app/core/grpo)"


class ToyGRPOConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reward: RewardKind
    steps: Annotated[int, Field(gt=0)] = 40
    tasks_per_step: Annotated[int, Field(gt=0)] = 8
    group_size: Annotated[int, Field(ge=2)] = 4
    lr: Annotated[float, Field(gt=0)] = 1.0
    clip_eps: Annotated[float, Field(gt=0, lt=1)] = 0.2
    beta: Annotated[float, Field(ge=0)] = 0.02
    epochs: Annotated[int, Field(gt=0)] = 2
    scale_rewards: bool = True
    mix_weight: Annotated[float, Field(ge=0, le=1)] = 0.5
    hacking_threshold: Annotated[float, Field(ge=0, le=1)] = 0.5
    seed: int = 0


@dataclass(frozen=True)
class ToyRun:
    summary: RunSummary
    curve: list[CurvePoint]
    hacking: list[HackingExample]
    policy: SoftmaxTable


def train_toy(
    config: ToyGRPOConfig,
    tasks: list[Task],
    judge: Judge,
    run_id: str,
    recorder: Recorder | None = None,
) -> ToyRun:
    """With a recorder, every episode is an item (`s<step>/<task>/g<n>`), every policy step a
    fake call record, and every training step a `train_step` line in the run log."""
    rng = random.Random(config.seed)
    reward_fn = make_reward(config.reward, judge, config.mix_weight)
    detector = HackingDetector(threshold=config.hacking_threshold)
    policy = new_policy()
    reference = policy.copy()
    curve: list[CurvePoint] = []
    for step in range(config.steps):
        old = policy.copy()
        samples: list[Sample] = []
        totals: list[float] = []
        passed: list[float] = []
        verifiable: list[float] = []
        judged: list[float] = []
        flags = 0
        for task in rng.sample(tasks, min(config.tasks_per_step, len(tasks))):
            group = []
            for g in range(config.group_size):
                agent = ToyAgent(old, rng, trial=g)
                player: Agent = agent
                if recorder is not None:
                    player = LoggedAgent(agent, recorder, provider="fake", deployment="toy-policy")
                item_id = f"s{step:03d}/{task.id}/g{g}"
                with episode_item(item_id, config.reward.value):
                    episode = run_episode(task, player, trial=g)
                    episode = episode.model_copy(update={"actions": agent.actions})
                    reward = reward_fn.score(task, episode)
                flagged = detector.observe(step, task, episode, reward) is not None
                flags += flagged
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
                group.append((agent.choices, reward))
                totals.append(reward.total)
                passed.append(float(episode.checks.passed))
                verifiable.append(reward.verifiable)
                if reward.judge is not None:
                    judged.append(reward.judge)
            advantages = group_advantages([r.total for _, r in group], scale=config.scale_rewards)
            for (choices, _), advantage in zip(group, advantages, strict=True):
                samples += [
                    Sample(s, a, advantage, old.logp(s, a), reference.logp(s, a))
                    for s, a in choices
                ]
        stats = grpo_update(
            policy,
            samples,
            lr=config.lr,
            clip_eps=config.clip_eps,
            beta=config.beta,
            epochs=config.epochs,
        )
        point = CurvePoint(
            step=step,
            episodes=len(totals),
            mean_reward=fmean(totals),
            success_rate=fmean(passed),
            verifiable_mean=fmean(verifiable),
            judge_mean=fmean(judged) if judged else None,
            hacking_rate=flags / len(totals),
            kl=stats.kl,
            policy=old.mean_probs(),
        )
        curve.append(point)
        if recorder is not None:
            log_step(recorder, point, clip_fraction=stats.clip_fraction)
    summary = RunSummary(
        id=run_id,
        kind=RunKind.TOY_GRPO,
        provenance=Provenance.FAKE,
        created_at=datetime.now(UTC),
        model=TOY_MODEL,
        trainer=TOY_TRAINER,
        reward_kind=config.reward,
        config={**config.model_dump(mode="json"), "judge": judge.name, "train_tasks": len(tasks)},
        final=curve[-1],
        hacking=detector.summarize(curve),
        notes="Toy policy in the real Kaavali environment with the fake judge; checks the "
        "pipeline, not any model.",
    )
    return ToyRun(summary=summary, curve=curve, hacking=detector.examples(), policy=policy)
