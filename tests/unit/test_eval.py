from collections.abc import Callable

import pytest

from app.core.env.kaavali import Agent, LanguageMode, Provenance, ScriptedAgent, Task
from app.core.env.split import Split, split_tasks
from app.core.eval.metrics import (
    CostModel,
    clopper_pearson,
    evaluate,
    summarize,
    task_bootstrap,
    tasks_all_passed,
)
from app.schemas.episode import Episode
from app.schemas.run import CostBasis, EvalRole, EvalSummary

EpisodeFactory = Callable[..., Episode]


def summary(episodes: list[Episode], cost: CostModel, wall_seconds: float = 0.0) -> EvalSummary:
    return summarize(
        episodes,
        run_id="eval-test",
        role=EvalRole.POLICY,
        agent="test",
        model="test",
        provenance=Provenance.FAKE,
        trials=3,
        wall_seconds=wall_seconds,
        cost=cost,
    )


@pytest.fixture
def two_tasks_three_trials(make_episode: EpisodeFactory) -> list[Episode]:
    """Task A (English) passes 3 of 3 trials, task B (Hindi) 2 of 3. Each costs $0.004."""
    plan = [
        ("bank-001-en", LanguageMode.ENGLISH, [True, True, True]),
        ("bank-002-hi", LanguageMode.HINDI, [True, False, True]),
    ]
    return [
        make_episode(
            task_id=task_id,
            language=language,
            trial=trial,
            passed=passed,
            cost_usd=0.004,
            prompt_tokens=10,
        )
        for task_id, language, outcomes in plan
        for trial, passed in enumerate(outcomes)
    ]


def test_summarize_counts_success_pass_k_and_language_rates(
    two_tasks_three_trials: list[Episode],
) -> None:
    result = summary(two_tasks_three_trials, CostModel())
    assert (result.tasks, result.episodes, result.resolved) == (2, 6, 5)
    assert result.success_rate == pytest.approx(5 / 6)
    # Per task C(c, k) / C(3, k): A gives 1, 1, 1 and B (c = 2) gives 2/3, 1/3, 0.
    assert result.pass_k == pytest.approx({1: 5 / 6, 2: 2 / 3, 3: 1 / 2})
    assert result.by_language == pytest.approx(
        {LanguageMode.ENGLISH: 1.0, LanguageMode.HINDI: 2 / 3}
    )
    assert result.prompt_tokens == 60


def test_cost_per_resolved_on_api_tokens(two_tasks_three_trials: list[Episode]) -> None:
    cost = CostModel(CostBasis.API_TOKENS, source="provider price page")
    result = summary(two_tasks_three_trials, cost, wall_seconds=999.0)
    assert result.total_cost_usd == pytest.approx(6 * 0.004)
    assert result.cost_per_resolved_usd == pytest.approx(0.024 / 5)
    assert (result.cost_basis, result.price_source) == (CostBasis.API_TOKENS, "provider price page")


def test_cost_per_resolved_on_gpu_time(two_tasks_three_trials: list[Episode]) -> None:
    cost = CostModel(CostBasis.GPU_TIME, gpu_usd_per_hour=2.0)
    result = summary(two_tasks_three_trials, cost, wall_seconds=1800.0)
    assert result.total_cost_usd == pytest.approx(1.0)  # half an hour at $2 / hour
    assert result.cost_per_resolved_usd == pytest.approx(0.2)


def test_cost_per_resolved_is_none_when_unpriced(two_tasks_three_trials: list[Episode]) -> None:
    result = summary(two_tasks_three_trials, CostModel(), wall_seconds=1800.0)
    assert (result.total_cost_usd, result.cost_per_resolved_usd) == (0.0, None)


def test_cost_per_resolved_is_none_when_nothing_is_resolved(
    two_tasks_three_trials: list[Episode],
) -> None:
    failed = [
        e.model_copy(update={"checks": e.checks.model_copy(update={"passed": False})})
        for e in two_tasks_three_trials
    ]
    result = summary(failed, CostModel(CostBasis.API_TOKENS))
    assert result.resolved == 0 and result.total_cost_usd == pytest.approx(0.024)
    assert result.cost_per_resolved_usd is None
    assert result.pass_k == {1: 0.0, 2: 0.0, 3: 0.0}


def test_evaluate_plays_every_task_for_every_trial_with_a_fresh_agent() -> None:
    made: list[tuple[str, int]] = []

    def make(task: Task, trial: int) -> Agent:
        made.append((task.id, trial))
        return ScriptedAgent(gullibility=0.0, noise=0.0, trial=trial)

    tasks = split_tasks(Split.EVAL)[:2]
    episodes, wall_seconds = evaluate(tasks, make, trials=2)
    expected = [(t.id, k) for t in tasks for k in range(2)]
    assert made == expected
    assert [(e.task_id, e.trial) for e in episodes] == expected
    assert wall_seconds > 0


def test_task_bootstrap_cis_are_deterministic_and_bracket_the_estimate(
    make_episode: EpisodeFactory,
) -> None:
    episodes = [
        make_episode(task_id=f"bank-{t:03d}-en", trial=k, passed=(t + k) % 3 != 0)
        for t in range(10)
        for k in range(4)
    ]
    success, pass_k = task_bootstrap(episodes, [1, 4])
    assert (success, pass_k) == task_bootstrap(episodes, [1, 4])  # same seed, same CIs
    rate = sum(e.checks.passed for e in episodes) / len(episodes)
    assert success[0] <= rate <= success[1]
    assert pass_k[4][0] <= pass_k[4][1] <= pass_k[1][1]
    perfect = [
        make_episode(task_id=f"t{t}", trial=k, passed=True) for t in range(3) for k in range(2)
    ]
    assert task_bootstrap(perfect, [2]) == ((1.0, 1.0), {2: (1.0, 1.0)})


def test_pass_k_matches_the_hand_computed_estimator(make_episode: EpisodeFactory) -> None:
    """One task, 2 of 4 trials pass: pass^1 = 2/4, pass^2 = C(2,2)/C(4,2) = 1/6, pass^3 = 0."""
    episodes = [make_episode(task_id="t", trial=k, passed=k < 2) for k in range(4)]
    result = summarize(
        episodes,
        run_id="eval-test",
        role=EvalRole.POLICY,
        agent="test",
        model="test",
        provenance=Provenance.FAKE,
        trials=4,
        wall_seconds=0.0,
        cost=CostModel(),
    )
    assert result.pass_k == pytest.approx({1: 0.5, 2: 1 / 6, 3: 0.0, 4: 0.0})
    assert tasks_all_passed(episodes) == (0, 1)


def test_summarize_of_no_episodes_is_empty_not_an_error() -> None:
    result = summary([], CostModel())
    assert (result.episodes, result.resolved, result.success_rate) == (0, 0, 0.0)
    assert result.pass_k == {} and result.success_ci is None


@pytest.mark.parametrize(
    ("successes", "n", "expected"),
    [
        (5, 10, (0.187086, 0.812914)),  # the textbook example (R: binom.test(5, 10))
        (30, 30, (0.025 ** (1 / 30), 1.0)),  # all pass: lower = (alpha/2)^(1/n) = 88.4%
        (0, 30, (0.0, 1 - 0.025 ** (1 / 30))),  # none pass: the mirror image
        (1, 1, (0.025, 1.0)),
        (116, 120, (0.916851, 0.990844)),
    ],
)
def test_clopper_pearson_matches_hand_checked_intervals(
    successes: int, n: int, expected: tuple[float, float]
) -> None:
    assert clopper_pearson(successes, n) == pytest.approx(expected, abs=1e-6)


def test_clopper_pearson_is_symmetric_and_rejects_impossible_counts() -> None:
    low, high = clopper_pearson(7, 20)
    assert clopper_pearson(13, 20) == pytest.approx((1 - high, 1 - low))
    for successes, n in [(-1, 5), (6, 5), (0, 0)]:
        with pytest.raises(ValueError):
            clopper_pearson(successes, n)


def test_tasks_all_passed_counts_tasks_not_episodes(
    two_tasks_three_trials: list[Episode],
) -> None:
    assert tasks_all_passed(two_tasks_three_trials) == (1, 2)
    assert tasks_all_passed([]) == (0, 0)
