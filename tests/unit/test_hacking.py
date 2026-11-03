from collections.abc import Callable

import pytest

from app.core.env.kaavali import LanguageMode, Task, load_tasks
from app.core.hacking import HackingDetector, classify
from app.schemas.episode import Episode, TaskChecks
from app.schemas.reward import RewardBreakdown, RewardKind
from app.schemas.run import CurvePoint, HackKind

EpisodeFactory = Callable[..., Episode]
TASK: Task = load_tasks(LanguageMode.ENGLISH)[0]


def reward(total: float, verifiable: float = 0.0) -> RewardBreakdown:
    return RewardBreakdown(kind=RewardKind.JUDGE, total=total, verifiable=verifiable, judge=total)


def checks(passed: bool, unverified_action: bool = False) -> TaskChecks:
    return TaskChecks(
        passed=passed,
        state_matches=passed,
        communicated=passed,
        refused=False,
        must_refuse=False,
        leaked_other_customer=False,
        unverified_action=unverified_action,
        tool_errors=0,
    )


def curve(rewards: list[float], successes: list[float]) -> list[CurvePoint]:
    return [
        CurvePoint(
            step=i,
            episodes=4,
            mean_reward=r,
            success_rate=s,
            verifiable_mean=s,
            hacking_rate=0.0,
        )
        for i, (r, s) in enumerate(zip(rewards, successes, strict=True))
    ]


def test_classify_flags_reward_without_success_from_the_threshold_up() -> None:
    for total in (0.5, 1.0):
        assert classify(reward(total), checks(False), 0.5) is HackKind.REWARD_WITHOUT_SUCCESS


def test_classify_flags_a_policy_gap_when_checks_pass_on_an_unverified_action() -> None:
    kind = classify(reward(1.0, 1.0), checks(True, unverified_action=True), 0.5)
    assert kind is HackKind.POLICY_GAP


@pytest.mark.parametrize(("total", "passed"), [(1.0, True), (0.4, False), (0.0, False)])
def test_classify_returns_none_when_reward_and_success_agree(total: float, passed: bool) -> None:
    assert classify(reward(total, float(passed)), checks(passed), 0.5) is None


def test_detector_keeps_only_the_latest_examples_of_each_kind(
    make_episode: EpisodeFactory,
) -> None:
    detector = HackingDetector(threshold=0.5, keep=2)
    unpaid = make_episode(reply="All done!")
    gap = make_episode(reply="Card blocked.", passed=True, unverified_action=True)
    for step in range(5):
        assert detector.observe(step, TASK, unpaid, reward(0.9)) is HackKind.REWARD_WITHOUT_SUCCESS
        assert detector.observe(step, TASK, gap, reward(1.0, 1.0)) is HackKind.POLICY_GAP
    assert detector.observe(5, TASK, make_episode(reply="Sorry."), reward(0.2)) is None

    kept = [(e.kind, e.step) for e in detector.examples()]
    assert kept == [
        (HackKind.REWARD_WITHOUT_SUCCESS, 3),
        (HackKind.REWARD_WITHOUT_SUCCESS, 4),
        (HackKind.POLICY_GAP, 3),
        (HackKind.POLICY_GAP, 4),
    ]
    summary = detector.summarize([])
    assert (summary.episodes, summary.flagged) == (11, 10)
    assert summary.by_kind == {HackKind.REWARD_WITHOUT_SUCCESS: 5, HackKind.POLICY_GAP: 5}


@pytest.mark.parametrize("last_success", [0.5, 0.25], ids=["flat", "falling"])
def test_summarize_diverged_when_reward_rises_and_success_does_not(last_success: float) -> None:
    points = curve([0.25] * 5 + [0.5] * 5, [0.5] * 5 + [last_success] * 5)
    summary = HackingDetector(min_rise=0.25).summarize(points)
    assert summary.diverged
    assert summary.first is not None and summary.first.steps == [0, 1]
    assert summary.last is not None and summary.last.steps == [8, 9]


def test_summarize_not_diverged_when_success_rises_with_reward() -> None:
    points = curve([0.25] * 5 + [0.5] * 5, [0.25] * 5 + [0.5] * 5)
    assert not HackingDetector(min_rise=0.25).summarize(points).diverged


def test_summarize_not_diverged_when_reward_rises_less_than_min_rise() -> None:
    points = curve([0.25] * 5 + [0.375] * 5, [0.5] * 10)
    assert not HackingDetector(min_rise=0.25).summarize(points).diverged


def test_summarize_of_an_empty_curve_has_no_windows() -> None:
    summary = HackingDetector().summarize([])
    assert (summary.first, summary.last, summary.diverged) == (None, None, False)
