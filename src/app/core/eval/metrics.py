"""Task success, pass^k (Kaavali's tau-bench estimator) and cost per resolved ticket."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from app.core.env.environment import CustomerFactory, run_episode
from app.core.env.kaavali import Agent, Provenance, Task, TrialResult, pass_hat_k
from app.core.runlog_io import Recorder, add_episode, episode_item
from app.schemas.episode import Episode
from app.schemas.run import CostBasis, EvalRole, EvalSummary

AgentFactory = Callable[[Task, int], Agent]

# Caps per evaluation episode, so a model's calls are bounded: Kaavali's scripted customer sends
# at most 3 messages (the opening, its verification details, and the details once more if asked
# again), and each customer message allows at most 6 agent calls. At most 18 calls per episode.
MAX_CUSTOMER_TURNS = 3
MAX_AGENT_STEPS = 6


@dataclass(frozen=True)
class CostModel:
    """How an evaluation is priced.

    API_TOKENS sums the per-call cost the client computed from the provider's token prices;
    GPU_TIME is wall-clock hours x the rented GPU's real $/hour; NONE leaves cost unpriced.
    """

    basis: CostBasis = CostBasis.NONE
    gpu_usd_per_hour: float = 0.0
    source: str = ""

    def total(self, episodes: Sequence[Episode], wall_seconds: float) -> float:
        if self.basis is CostBasis.API_TOKENS:
            return sum(e.cost_usd for e in episodes)
        if self.basis is CostBasis.GPU_TIME:
            return wall_seconds / 3600 * self.gpu_usd_per_hour
        return 0.0


def _trial(e: Episode) -> TrialResult:
    return TrialResult(
        task_id=e.task_id,
        base_id=e.base_id,
        language=e.language,
        trial=e.trial,
        passed=e.checks.passed,
        refused=e.checks.refused,
        must_refuse=e.checks.must_refuse,
        turns=e.turns,
    )


def summarize(
    episodes: Sequence[Episode],
    *,
    run_id: str,
    role: EvalRole,
    agent: str,
    model: str,
    provenance: Provenance,
    trials: int,
    wall_seconds: float,
    cost: CostModel,
) -> EvalSummary:
    results = [_trial(e) for e in episodes]
    resolved = sum(e.checks.passed for e in episodes)
    total = cost.total(episodes, wall_seconds)
    priced = cost.basis is not CostBasis.NONE
    languages = sorted({e.language for e in episodes})
    return EvalSummary(
        run_id=run_id,
        role=role,
        agent=agent,
        model=model,
        provenance=provenance,
        tasks=len({e.task_id for e in episodes}),
        trials=trials,
        episodes=len(episodes),
        resolved=resolved,
        success_rate=resolved / len(episodes) if episodes else 0.0,
        pass_k={k: pass_hat_k(results, k) for k in range(1, trials + 1)} if results else {},
        by_language={
            lang: fmean(e.checks.passed for e in episodes if e.language == lang)
            for lang in languages
        },
        prompt_tokens=sum(e.prompt_tokens for e in episodes),
        completion_tokens=sum(e.completion_tokens for e in episodes),
        wall_seconds=wall_seconds,
        total_cost_usd=total,
        cost_basis=cost.basis,
        price_source=cost.source,
        cost_per_resolved_usd=total / resolved if priced and resolved else None,
    )


def evaluate(
    tasks: Sequence[Task],
    make_agent: AgentFactory,
    *,
    trials: int,
    make_customer: CustomerFactory | None = None,
    recorder: Recorder | None = None,
    arm: str = "",
) -> tuple[list[Episode], float]:
    """`trials` episodes of every task, each with a fresh agent and bank. Returns wall seconds.

    With a recorder, every episode is one item record (`<task id>/t<trial>`), and the calls it
    makes are tagged with that item.
    """
    start = time.perf_counter()
    episodes = []
    for task in tasks:
        for trial in range(trials):
            item_id = f"{task.id}/t{trial}"
            with episode_item(item_id, arm):
                episode = run_episode(
                    task,
                    make_agent(task, trial),
                    trial=trial,
                    customer=make_customer(task) if make_customer else None,
                    max_turns=MAX_CUSTOMER_TURNS,
                    max_agent_steps=MAX_AGENT_STEPS,
                )
            if recorder is not None:
                add_episode(recorder, item_id=item_id, arm=arm, task=task, episode=episode)
            episodes.append(episode)
    return episodes, time.perf_counter() - start
