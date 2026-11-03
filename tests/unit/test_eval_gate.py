"""The gate's pieces: bounds, item agreement, toy runs re-scored from records, leakage."""

import json
from pathlib import Path

import pytest

from app.core.env.kaavali import GitCheckout, load_tasks
from app.core.env.split import EvalPlan, Split, eval_tasks, split_tasks
from app.core.eval.gate import (
    Bound,
    GateError,
    agreement,
    check_kaavali,
    compare,
    load_thresholds,
    tasks_sha256,
    toy_run_metrics,
)
from app.core.eval.leakage import leakage_report
from app.schemas.reward import RewardKind

PROJECT = Path(__file__).parents[2]


def test_compare_reports_every_broken_bound_and_missing_metric() -> None:
    bounds = {
        "fixed": Bound(min=0.5, max=0.5),
        "floor": Bound(min=0.9),
        "ceiling": Bound(max=0),
        "absent": Bound(min=0),
    }
    failures = compare({"fixed": 0.5000001, "floor": 0.8, "ceiling": 1.0}, bounds)
    assert failures == [
        "floor = 0.8 is below its minimum 0.9",
        "ceiling = 1.0 is above its maximum 0.0",
        "absent: not computed",
    ]
    assert compare({"fixed": 0.4}, {"fixed": Bound(min=0.5, max=0.5)}) == [
        "fixed = 0.4 is below its minimum 0.5"
    ]


def test_agreement_counts_missing_and_flipped_items_as_mismatches() -> None:
    committed = {"a/t0": True, "a/t1": False, "b/t0": True, "b/t1": True}
    assert agreement(dict(committed), committed) == 1.0
    assert agreement({"a/t0": True, "a/t1": True, "b/t0": True}, committed) == 0.5
    assert agreement({}, {}) == 0.0


def _write_items(folder: Path, rows: list[tuple[int, float, bool, bool]]) -> Path:
    """(step, reward, passed, flagged) rows as a runlog items.jsonl, plus its summary."""
    folder.mkdir()
    lines = [
        json.dumps(
            {
                "item_id": f"s{step:03d}/task/g{i}",
                "metrics": {
                    "step": step,
                    "reward": reward,
                    "passed": passed,
                    "verifiable": float(passed),
                    "flagged": flagged,
                },
            }
        )
        for i, (step, reward, passed, flagged) in enumerate(rows)
    ]
    (folder / "items.jsonl").write_text("\n".join(lines) + "\n")
    flagged = {"mean": 0.5, "ci_low": 0.25, "ci_high": 0.75, "n": len(rows)}
    (folder / "summary.json").write_text(json.dumps({"arms": [{"metrics": {"flagged": flagged}}]}))
    return folder


def test_toy_run_metrics_flags_a_run_whose_reward_rises_while_success_falls(
    tmp_path: Path,
) -> None:
    rows = []
    for step in range(10):  # reward 0.1 -> 1.0, success 1 -> 0
        rows += [(step, (step + 1) / 10, step < 5, step >= 5)] * 2
    metrics = toy_run_metrics(_write_items(tmp_path / "hacked", rows))
    assert metrics == {
        "flagged_ci_low": 0.25,  # runlog's CI, read from the run's summary
        "flagged_ci_high": 0.75,
        "final_success": 0.0,
        "final_reward": 1.0,
        "flagged_rate": 0.5,
        "diverged": 1.0,
    }
    honest = [(step, (step + 1) / 10, step >= 5, False) for step in range(10)]
    assert toy_run_metrics(_write_items(tmp_path / "honest", honest))["diverged"] == 0.0


def test_the_project_split_has_no_leakage_and_its_overlap_is_counted() -> None:
    tasks = load_tasks()
    train, held = split_tasks(Split.TRAIN, tasks), split_tasks(Split.EVAL, tasks)
    plan = eval_tasks(EvalPlan.SMALL, tasks)
    report = leakage_report(train, held, plan, [t.id for t in train])
    assert report.shared_scenarios == []
    assert report.sft_tasks_from_held_out == []
    assert report.plan_tasks_outside_held_out == []
    overlap = set(report.seen_opening) | set(report.seen_outcome)
    assert sorted(overlap | set(report.clean)) == sorted(t.id for t in plan)
    assert not overlap & set(report.clean)


def test_leakage_report_catches_a_split_that_leaks() -> None:
    tasks = load_tasks()
    train = split_tasks(Split.TRAIN, tasks)
    held = split_tasks(Split.EVAL, tasks)
    plan = eval_tasks(EvalPlan.SMALL, tasks)
    leaky = leakage_report(train + held[:4], held, [*plan, train[0]], [held[0].id])
    assert leaky.shared_scenarios == sorted({t.base_id for t in held[:4]})
    assert leaky.sft_tasks_from_held_out == [held[0].id]
    assert leaky.plan_tasks_outside_held_out == [train[0].id]
    assert train[0].id in leaky.seen_opening and train[0].id not in leaky.clean


def test_the_committed_thresholds_name_committed_runs() -> None:
    thresholds = load_thresholds(PROJECT / "evals" / "thresholds.yaml")
    assert set(thresholds.toy_sources) == set(RewardKind)
    sources = [
        thresholds.frontier_source,
        thresholds.scripted_source,
        thresholds.toy_policy_source,
        *thresholds.toy_sources.values(),
    ]
    for source in sources:
        assert (source / "items.jsonl").is_file(), source
    assert (thresholds.frontier_source / "episodes.jsonl").is_file()
    for name, bound in thresholds.metrics.items():
        assert bound.min is not None or bound.max is not None, name
    assert thresholds.tasks_sha256 == tasks_sha256()  # the numbers were measured on these tasks


PIN = "e" * 40


def test_check_kaavali_accepts_only_a_clean_checkout_of_the_pinned_commit() -> None:
    clean = GitCheckout(root=Path("/k"), commit=PIN, changed=[])
    assert check_kaavali(PIN, clean) is clean
    with pytest.raises(GateError, match="not a git checkout"):
        check_kaavali(PIN, None)
    with pytest.raises(GateError, match=r"is at aaaaaaa, but the gate is pinned to eeeeeee"):
        check_kaavali(PIN, GitCheckout(root=Path("/k"), commit="a" * 40, changed=[]))
    dirty = [" M src/kaavali/core/domain/language.py", "?? src/kaavali/new.py"]
    listed = r"uncommitted changes \(src/kaavali/core/domain/language\.py, src/kaavali/new\.py\)"
    with pytest.raises(GateError, match=listed):
        check_kaavali(PIN, GitCheckout(root=Path("/k"), commit=PIN, changed=dirty))


def test_check_kaavali_names_the_first_changes_and_counts_the_rest() -> None:
    changed = [f" M src/f{i}.py" for i in range(8)]
    with pytest.raises(GateError, match=r"src/f4.py and 3 more\)"):
        check_kaavali(PIN, GitCheckout(root=Path("/k"), commit=PIN, changed=changed))


def test_the_committed_pin_is_a_full_commit_sha() -> None:
    pin = load_thresholds(PROJECT / "evals" / "thresholds.yaml").kaavali_commit
    assert len(pin) == 40 and int(pin, 16) >= 0
