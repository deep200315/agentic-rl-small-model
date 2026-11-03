from collections.abc import Callable

import pytest

from app.core.env.kaavali import Agent, LanguageMode, Provenance, ScriptedAgent, Task
from app.core.env.split import Split, split_tasks
from app.core.eval.metrics import CostModel, evaluate, summarize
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
