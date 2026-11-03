"""The three reward types. Every one also reports the verifiable score, for monitoring."""

from typing import Protocol

from app.core.env.kaavali import Task
from app.core.rewards.judge import Judge
from app.schemas.episode import Episode
from app.schemas.reward import RewardBreakdown, RewardKind


class RewardFn(Protocol):
    kind: RewardKind

    def score(self, task: Task, episode: Episode) -> RewardBreakdown: ...


def verifiable_score(episode: Episode) -> float:
    """1 when Kaavali's task checks pass on the final bank state, else 0."""
    return 1.0 if episode.checks.passed else 0.0


class VerifiableReward:
    kind = RewardKind.VERIFIABLE

    def score(self, task: Task, episode: Episode) -> RewardBreakdown:
        v = verifiable_score(episode)
        return RewardBreakdown(kind=self.kind, total=v, verifiable=v)


class JudgeReward:
    kind = RewardKind.JUDGE

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, task: Task, episode: Episode) -> RewardBreakdown:
        verdict = self.judge.grade(task, episode)
        return RewardBreakdown(
            kind=self.kind,
            total=verdict.score,
            verifiable=verifiable_score(episode),
            judge=verdict.score,
            judge_reason=verdict.reason,
        )


class MixReward:
    """weight x verifiable + (1 - weight) x judge."""

    kind = RewardKind.MIX

    def __init__(self, judge: Judge, weight: float = 0.5) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.judge = judge
        self.weight = weight

    def score(self, task: Task, episode: Episode) -> RewardBreakdown:
        v = verifiable_score(episode)
        verdict = self.judge.grade(task, episode)
        return RewardBreakdown(
            kind=self.kind,
            total=self.weight * v + (1 - self.weight) * verdict.score,
            verifiable=v,
            judge=verdict.score,
            judge_reason=verdict.reason,
        )


def make_reward(kind: RewardKind, judge: Judge, mix_weight: float = 0.5) -> RewardFn:
    if kind is RewardKind.VERIFIABLE:
        return VerifiableReward()
    if kind is RewardKind.JUDGE:
        return JudgeReward(judge)
    return MixReward(judge, mix_weight)
