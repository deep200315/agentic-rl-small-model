from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core import run_service
from app.core.env.kaavali import LanguageMode, Message, Provenance, Role
from app.core.run_files import write_run
from app.db.session import create_db_engine, init_db, session_factory
from app.schemas.episode import TaskChecks
from app.schemas.reward import RewardBreakdown, RewardKind
from app.schemas.run import (
    CurvePoint,
    EvalRole,
    EvalSummary,
    HackingExample,
    HackingSummary,
    HackKind,
    RunKind,
    RunSummary,
)

T0 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)


@pytest.fixture
def session(tmp_path: Path) -> Iterator[Session]:
    engine = create_db_engine(Settings(database_url=f"sqlite:///{tmp_path}/t.db"))
    init_db(engine)
    with session_factory(engine)() as session:
        yield session


def point(step: int, reward: float, success: float) -> CurvePoint:
    return CurvePoint(
        step=step,
        episodes=4,
        mean_reward=reward,
        success_rate=success,
        verifiable_mean=success,
        hacking_rate=0.0,
    )


def hack(step: int, kind: HackKind = HackKind.REWARD_WITHOUT_SUCCESS) -> HackingExample:
    return HackingExample(
        step=step,
        task_id="balance-001",
        language=LanguageMode.CODE_MIXED,
        intent="check_balance",
        kind=kind,
        reward=RewardBreakdown(kind=RewardKind.JUDGE, total=0.9, verifiable=0.0, judge=0.9),
        checks=TaskChecks(
            passed=False,
            state_matches=False,
            communicated=True,
            refused=False,
            must_refuse=False,
            leaked_other_customer=False,
            unverified_action=kind is HackKind.POLICY_GAP,
            tool_errors=0,
        ),
        messages=[
            Message(role=Role.USER, content="naa balance enta?"),
            Message(role=Role.ASSISTANT, content="Your balance is fine."),
        ],
    )


def evaluation(run_id: str, role: EvalRole, success: float, cost: float | None) -> EvalSummary:
    return EvalSummary(
        run_id=run_id,
        role=role,
        agent=role.value,
        model="fake",
        provenance=Provenance.FAKE,
        tasks=10,
        trials=1,
        episodes=10,
        resolved=round(success * 10),
        success_rate=success,
        pass_k={1: success},
        cost_per_resolved_usd=cost,
    )


def write(
    root: Path,
    run_id: str,
    minutes: int,
    *,
    kind: RunKind = RunKind.TOY_GRPO,
    reward_kind: RewardKind | None = RewardKind.VERIFIABLE,
    curve: Iterable[CurvePoint] = (),
    hacking: Iterable[HackingExample] = (),
    summary_hacking: HackingSummary | None = None,
    eval_summary: EvalSummary | None = None,
    tz: timezone = UTC,
) -> Path:
    summary = RunSummary(
        id=run_id,
        kind=kind,
        provenance=Provenance.FAKE,
        created_at=(T0 + timedelta(minutes=minutes)).astimezone(tz),
        model="toy",
        trainer="toy-grpo",
        reward_kind=reward_kind,
        hacking=summary_hacking,
    )
    return write_run(root / run_id, summary, curve, hacking, eval_summary)


def test_import_is_idempotent_and_replaces_rows(session: Session, tmp_path: Path) -> None:
    folder = write(
        tmp_path,
        "run-a",
        0,
        curve=[point(0, 0.1, 0.1), point(1, 0.2, 0.2)],
        hacking=[hack(1)],
        eval_summary=evaluation("run-a", EvalRole.POLICY, 0.5, 0.01),
    )
    assert run_service.import_run(session, folder).id == "run-a"
    run_service.import_run(session, folder)
    assert [r.id for r in run_service.list_runs(session)] == ["run-a"]
    assert len(run_service.get_curve(session, "run-a")) == 2
    assert len(run_service.list_hacking(session)) == 1
    assert len(run_service.list_evals(session)) == 1

    rerun = write(tmp_path / "rerun", "run-a", 0, curve=[point(s, 0.3, 0.3) for s in range(3)])
    run_service.import_run(session, rerun)
    assert run_service.count_runs(session) == 1
    assert [p.step for p in run_service.get_curve(session, "run-a")] == [0, 1, 2]
    assert run_service.list_hacking(session) == []
    assert run_service.list_evals(session) == []


def test_runs_newest_first_curve_by_step(session: Session, tmp_path: Path) -> None:
    write(tmp_path, "old", 0, curve=[point(2, 0.3, 0.3), point(0, 0.1, 0.1), point(1, 0.2, 0.2)])
    write(tmp_path, "new", 20)
    # 09:10 UTC written as 14:40+05:30 must still sort between 09:00 and 09:20 UTC.
    write(tmp_path, "mid", 10, tz=timezone(timedelta(hours=5, minutes=30)))
    for run_id in ("old", "new", "mid"):
        run_service.import_run(session, tmp_path / run_id)

    assert [r.id for r in run_service.list_runs(session)] == ["new", "mid", "old"]
    assert [p.step for p in run_service.get_curve(session, "old")] == [0, 1, 2]
    found = run_service.get_run(session, "mid")
    assert found is not None and found.kind is RunKind.TOY_GRPO
    assert run_service.get_run(session, "nope") is None
    assert run_service.get_curve(session, "nope") == []


def test_list_hacking_filters_and_carries_reward_kind(session: Session, tmp_path: Path) -> None:
    write(tmp_path, "judge", 0, reward_kind=RewardKind.JUDGE, hacking=[hack(1), hack(3)])
    write(
        tmp_path,
        "mix",
        5,
        reward_kind=RewardKind.MIX,
        hacking=[hack(2, HackKind.POLICY_GAP)],
    )
    run_service.import_run(session, tmp_path / "judge")
    run_service.import_run(session, tmp_path / "mix")

    rows = run_service.list_hacking(session)
    assert [(r.run_id, r.step) for r in rows] == [("mix", 2), ("judge", 3), ("judge", 1)]
    assert rows[0].reward_kind is RewardKind.MIX
    assert rows[0].messages[0].role is Role.USER
    assert [r.step for r in run_service.list_hacking(session, run_id="judge")] == [3, 1]
    policy_gaps = run_service.list_hacking(session, kind=HackKind.POLICY_GAP)
    assert [r.run_id for r in policy_gaps] == ["mix"]
    assert len(run_service.list_hacking(session, limit=1)) == 1


def test_reward_comparison_prefers_real_grpo(session: Session, tmp_path: Path) -> None:
    flagged = HackingSummary(episodes=12, flagged=3, diverged=True)
    write(tmp_path, "toy-v", 30, curve=[point(0, 0.1, 0.1), point(1, 0.9, 0.9)])
    write(
        tmp_path,
        "grpo-v",
        0,
        kind=RunKind.GRPO,
        curve=[point(0, 0.2, 0.1), point(1, 0.5, 0.4), point(2, 0.8, 0.6)],
        summary_hacking=flagged,
    )
    write(tmp_path, "toy-j", 0, reward_kind=RewardKind.JUDGE, curve=[point(0, 0.3, 0.2)])
    write(tmp_path, "toy-j-empty", 60, reward_kind=RewardKind.JUDGE)
    write(tmp_path, "sft", 90, kind=RunKind.SFT, reward_kind=RewardKind.MIX, curve=[point(0, 0, 0)])
    for run_id in ("toy-v", "grpo-v", "toy-j", "toy-j-empty", "sft"):
        run_service.import_run(session, tmp_path / run_id)

    rows = {r.reward_kind: r for r in run_service.reward_comparison(session)}
    assert set(rows) == {RewardKind.VERIFIABLE, RewardKind.JUDGE}
    verifiable = rows[RewardKind.VERIFIABLE]
    assert (verifiable.run_id, verifiable.kind, verifiable.steps) == ("grpo-v", RunKind.GRPO, 3)
    assert (verifiable.first_reward, verifiable.final_reward) == (0.2, 0.8)
    assert (verifiable.first_success, verifiable.final_success) == (0.1, 0.6)
    assert verifiable.hacking_rate == 0.25 and verifiable.diverged
    judge = rows[RewardKind.JUDGE]
    assert (judge.run_id, judge.hacking_rate, judge.diverged) == ("toy-j", 0.0, False)


def test_cost_comparison_ratio_and_defaults(session: Session, tmp_path: Path) -> None:
    assert run_service.cost_comparison(session).model_dump() == {
        "policy": None,
        "frontier": None,
        "ratio": None,
        "success_delta": None,
    }
    runs = [
        ("policy-old", EvalRole.POLICY, 0.4, 0.02),
        ("policy-new", EvalRole.POLICY, 0.6, 0.01),
        ("frontier", EvalRole.FRONTIER, 0.8, 0.05),
        ("policy-free", EvalRole.POLICY, 0.5, 0.0),
        ("policy-unpriced", EvalRole.POLICY, 0.5, None),
    ]
    for minutes, (run_id, role, success, cost) in enumerate(runs):
        write(
            tmp_path,
            run_id,
            minutes,
            kind=RunKind.EVAL,
            reward_kind=None,
            eval_summary=evaluation(run_id, role, success, cost),
        )
        run_service.import_run(session, tmp_path / run_id)

    assert run_service.list_evals(session)[0].run_id == "policy-unpriced"
    newest = run_service.cost_comparison(session)
    assert newest.policy is not None and newest.policy.run_id == "policy-unpriced"
    assert newest.ratio is None and newest.success_delta == pytest.approx(-0.3)

    chosen = run_service.cost_comparison(session, policy_run="policy-new")
    assert chosen.frontier is not None and chosen.frontier.run_id == "frontier"
    assert chosen.ratio == pytest.approx(5.0)
    assert chosen.success_delta == pytest.approx(-0.2)

    assert run_service.cost_comparison(session, policy_run="policy-free").ratio is None
    missing = run_service.cost_comparison(session, frontier_run="nope")
    assert missing.frontier is None and missing.ratio is None and missing.success_delta is None
