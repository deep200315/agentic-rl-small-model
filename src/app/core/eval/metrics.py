"""Task success, pass^k (Kaavali's tau-bench estimator) and cost per resolved ticket."""

import contextvars
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from math import comb, exp, lgamma, log
from statistics import fmean

from app.core.env.environment import CustomerFactory, run_episode
from app.core.env.kaavali import Agent, Provenance, Task, TrialResult, pass_hat_k
from app.core.rewards.reward import VerifiableReward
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


def task_bootstrap(
    episodes: Sequence[Episode],
    ks: Sequence[int],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[tuple[float, float], dict[int, tuple[float, float]]]:
    """95% CIs for task success and pass^k, resampling whole tasks (a task's trials together),
    since trials of one task are not independent. Deterministic for a seed."""
    outcomes: dict[str, list[bool]] = defaultdict(list)
    for e in episodes:
        outcomes[e.task_id].append(e.checks.passed)
    tasks = [(sum(v), len(v)) for v in outcomes.values()]
    rng = random.Random(seed)
    success: list[float] = []
    pass_k: dict[int, list[float]] = {k: [] for k in ks}
    for _ in range(resamples):
        sample = [rng.choice(tasks) for _ in tasks]
        success.append(sum(c for c, _ in sample) / sum(n for _, n in sample))
        for k in ks:
            pass_k[k].append(fmean(comb(c, k) / comb(n, k) for c, n in sample))

    def interval(values: list[float]) -> tuple[float, float]:
        ordered = sorted(values)
        low = ordered[int((1 - level) / 2 * (len(ordered) - 1))]
        high = ordered[int((1 + level) / 2 * (len(ordered) - 1))]
        return low, high

    return interval(success), {k: interval(v) for k, v in pass_k.items()}


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n does not overflow."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = log(p), log(1 - p)
    return sum(
        exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * lp + (n - i) * lq)
        for i in range(k + 1)
    )


def clopper_pearson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """The exact (Clopper-Pearson) two-sided CI for a binomial rate.

    Unlike the bootstrap it does not collapse at 0% or 100%: with every one of n successes the
    lower bound is ((1 - level) / 2) ** (1 / n), 88.4% for 30 of 30. Found by bisection on the
    binomial tail, so no SciPy is needed.
    """
    if not 0 <= successes <= n or n == 0:
        raise ValueError(f"need 0 <= successes <= n and n > 0, got {successes} of {n}")
    tail = (1 - level) / 2

    def solve(f: Callable[[float], float]) -> float:  # f rises from <0 to >0 on [0, 1]
        low, high = 0.0, 1.0
        for _ in range(100):
            mid = (low + high) / 2
            low, high = (mid, high) if f(mid) < 0 else (low, mid)
        return (low + high) / 2

    # lower: P(X >= successes | p) = tail; upper: P(X <= successes | p) = tail.
    lower = (
        0.0 if successes == 0 else solve(lambda p: 1 - _binomial_cdf(successes - 1, n, p) - tail)
    )
    upper = 1.0 if successes == n else solve(lambda p: tail - _binomial_cdf(successes, n, p))
    return lower, upper


def tasks_all_passed(episodes: Sequence[Episode]) -> tuple[int, int]:
    """(tasks whose every trial passed, tasks): the count behind pass^k at k = trials."""
    outcomes: dict[str, list[bool]] = defaultdict(list)
    for e in episodes:
        outcomes[e.task_id].append(e.checks.passed)
    return sum(all(v) for v in outcomes.values()), len(outcomes)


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
    success_ci, pass_k_ci = (
        task_bootstrap(episodes, range(1, trials + 1)) if episodes else (None, {})
    )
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
        success_ci=success_ci,
        pass_k_ci=pass_k_ci,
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
    concurrency: int = 1,
) -> tuple[list[Episode], float]:
    """`trials` episodes of every task, each with a fresh agent and bank. Returns wall seconds.

    With a recorder, every episode is one item record (`<task id>/t<trial>`), and the calls it
    makes are tagged with that item. With `concurrency` > 1, that many episodes run at once in
    threads (a model server batches them); the episodes and item records still come back in
    the order one at a time would give, so every number computed from them is the same.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, not {concurrency}")
    start = time.perf_counter()
    jobs = [(task, trial) for task in tasks for trial in range(trials)]

    def play(task: Task, trial: int) -> Episode:
        with episode_item(f"{task.id}/t{trial}", arm):
            return run_episode(
                task,
                make_agent(task, trial),
                trial=trial,
                customer=make_customer(task) if make_customer else None,
                max_turns=MAX_CUSTOMER_TURNS,
                max_agent_steps=MAX_AGENT_STEPS,
            )

    pool = ThreadPoolExecutor(concurrency, "arl-eval") if concurrency > 1 else None
    results: Iterator[Episode]
    if pool is None:
        results = (play(task, trial) for task, trial in jobs)  # one at a time, as they are read
    else:  # each in a copy of this context, so its calls are tagged with its own item
        futures = [
            pool.submit(contextvars.copy_context().run, partial(play, task, trial))
            for task, trial in jobs
        ]
        results = (future.result() for future in futures)
    episodes = []
    try:
        for (task, trial), episode in zip(jobs, results, strict=True):
            if recorder is not None:
                reward = VerifiableReward().score(task, episode)
                add_episode(
                    recorder,
                    item_id=f"{task.id}/t{trial}",
                    arm=arm,
                    task=task,
                    episode=episode,
                    reward=reward,
                )
            episodes.append(episode)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)  # after an error: no new episodes start
    return episodes, time.perf_counter() - start
