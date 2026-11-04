"""GRPO (group relative policy optimisation) for a policy with exact log-prob gradients.

Per task, a group of G episodes is sampled from the current policy; each episode's advantage is
its reward minus the group mean, divided by the group's standard deviation (`scale=False` keeps
only the mean, as in Dr. GRPO). The update maximises the clipped surrogate
min(r A, clip(r, 1 - eps, 1 + eps) A) with r = pi / pi_old, minus beta times the k3 estimate of
KL(pi || pi_ref), averaged over every action taken (here one action is one "token").

On the GPU the same clipped surrogate is ART's `LocalBackend.train(loss_fn="ppo")` (eps 0.2)
over the model's tokens. ART also offers "cispo", its default, which clips a detached importance
weight times the log-prob (art/loss.py:317-377); the stages never use it. ART adds no KL term
(kl_penalty_coef 0), so the beta * k3 penalty here is the toy's alone.

`SoftmaxTable` is the toy policy: one row of logits per state.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, pstdev

from pydantic import BaseModel, ConfigDict


def group_advantages(
    rewards: Sequence[float], *, scale: bool = True, eps: float = 1e-6
) -> list[float]:
    mean = fmean(rewards)
    if not scale:
        return [r - mean for r in rewards]
    std = pstdev(rewards)
    return [(r - mean) / (std + eps) for r in rewards]


class TableState(BaseModel):
    """A SoftmaxTable on disk (`policy.json`)."""

    model_config = ConfigDict(frozen=True)

    states: list[str]
    actions: list[str]
    logits: dict[str, list[float]]


class SoftmaxTable:
    def __init__(self, states: Sequence[str], actions: Sequence[str]) -> None:
        self.states = tuple(states)
        self.actions = tuple(actions)
        self.logits = {s: [0.0] * len(self.actions) for s in self.states}

    def probs(self, state: str) -> list[float]:
        row = self.logits[state]
        top = max(row)
        exps = [math.exp(x - top) for x in row]
        total = sum(exps)
        return [e / total for e in exps]

    def logp(self, state: str, action: int) -> float:
        return math.log(self.probs(state)[action])

    def sample(self, state: str, rng: random.Random) -> int:
        return rng.choices(range(len(self.actions)), weights=self.probs(state))[0]

    def greedy(self, state: str) -> int:
        probs = self.probs(state)
        return probs.index(max(probs))

    def mean_probs(self) -> dict[str, float]:
        rows = [self.probs(s) for s in self.states]
        return {a: fmean(row[i] for row in rows) for i, a in enumerate(self.actions)}

    def copy(self) -> "SoftmaxTable":
        twin = SoftmaxTable(self.states, self.actions)
        twin.logits = {s: list(row) for s, row in self.logits.items()}
        return twin

    def dump(self) -> TableState:
        return TableState(states=list(self.states), actions=list(self.actions), logits=self.logits)

    @classmethod
    def load(cls, state: TableState) -> "SoftmaxTable":
        table = cls(state.states, state.actions)
        table.logits = {s: list(row) for s, row in state.logits.items()}
        return table


@dataclass(frozen=True)
class Sample:
    """One action taken in one episode, with its episode's advantage."""

    state: str
    action: int
    advantage: float
    old_logp: float
    ref_logp: float


@dataclass(frozen=True)
class UpdateStats:
    objective: float
    kl: float
    clip_fraction: float


def grpo_update(
    policy: SoftmaxTable,
    samples: Sequence[Sample],
    *,
    lr: float,
    clip_eps: float = 0.2,
    beta: float = 0.02,
    epochs: int = 1,
) -> UpdateStats:
    """Gradient ascent on the GRPO objective, in place. Stats are from the last epoch."""
    if not samples:
        return UpdateStats(objective=0.0, kl=0.0, clip_fraction=0.0)
    objective = kl = 0.0
    clipped = 0
    for _ in range(epochs):
        grads = {s: [0.0] * len(policy.actions) for s in policy.states}
        objective = kl = 0.0
        clipped = 0
        for x in samples:
            probs = policy.probs(x.state)
            logp = math.log(probs[x.action])
            ratio = math.exp(logp - x.old_logp)
            bounded = min(max(ratio, 1 - clip_eps), 1 + clip_eps)
            surrogate = min(ratio * x.advantage, bounded * x.advantage)
            # d(surrogate)/d(logp) is ratio * A when the unclipped term is the min, else 0.
            keeps_gradient = ratio * x.advantage <= bounded * x.advantage
            clipped += not keeps_gradient
            ref_ratio = math.exp(x.ref_logp - logp)
            k3 = ref_ratio - math.log(ref_ratio) - 1
            objective += surrogate - beta * k3
            kl += k3
            # d(k3)/d(logp) = 1 - ref_ratio.
            d_logp = (ratio * x.advantage if keeps_gradient else 0.0) - beta * (1 - ref_ratio)
            for b, p in enumerate(probs):
                grads[x.state][b] += d_logp * ((1.0 if b == x.action else 0.0) - p)
        n = len(samples)
        for s, row in grads.items():
            policy.logits[s] = [w + lr * g / n for w, g in zip(policy.logits[s], row, strict=True)]
    n = len(samples)
    return UpdateStats(objective=objective / n, kl=kl / n, clip_fraction=clipped / n)
