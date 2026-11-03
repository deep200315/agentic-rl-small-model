"""Load run folders into the database and answer the dashboard's questions."""

import json
from datetime import UTC
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.run_files import read_run
from app.models.run import CurvePointRow, EvalRow, HackingExampleRow, RunRow
from app.schemas.api import HackingExampleOut, RewardComparisonRow
from app.schemas.reward import RewardKind
from app.schemas.run import (
    CostComparison,
    CurvePoint,
    EvalRole,
    EvalSummary,
    HackKind,
    RunKind,
    RunSummary,
)


def import_run(session: Session, folder: Path) -> RunSummary:
    """Store one run folder. Importing the same run id again replaces all of its rows."""
    files = read_run(folder)
    summary = files.summary
    old = session.get(RunRow, summary.id)
    if old is not None:
        session.delete(old)
        session.flush()
    session.add(
        RunRow(
            id=summary.id,
            kind=summary.kind,
            reward_kind=summary.reward_kind,
            provenance=summary.provenance,
            # SQLite drops the offset, so store UTC to keep newest-first ordering right.
            created_at=summary.created_at.astimezone(UTC),
            summary_json=summary.model_dump_json(),
            curve=[CurvePointRow(step=p.step, point_json=p.model_dump_json()) for p in files.curve],
            hacking=[
                HackingExampleRow(kind=h.kind, step=h.step, example_json=h.model_dump_json())
                for h in files.hacking
            ],
            eval=EvalRow(role=files.eval.role, eval_json=files.eval.model_dump_json())
            if files.eval is not None
            else None,
        )
    )
    session.commit()
    return summary


def count_runs(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(RunRow)) or 0


def list_runs(session: Session) -> list[RunSummary]:
    rows = session.scalars(select(RunRow).order_by(RunRow.created_at.desc()))
    return [RunSummary.model_validate_json(row.summary_json) for row in rows]


def get_run(session: Session, run_id: str) -> RunSummary | None:
    row = session.get(RunRow, run_id)
    return RunSummary.model_validate_json(row.summary_json) if row is not None else None


def get_curve(session: Session, run_id: str) -> list[CurvePoint]:
    query = (
        select(CurvePointRow.point_json)
        .where(CurvePointRow.run_id == run_id)
        .order_by(CurvePointRow.step)
    )
    return [CurvePoint.model_validate_json(js) for js in session.scalars(query)]


def list_hacking(
    session: Session,
    *,
    run_id: str | None = None,
    kind: HackKind | None = None,
    limit: int = 50,
) -> list[HackingExampleOut]:
    """Flagged episodes, newest run first and latest step first within a run."""
    query = (
        select(HackingExampleRow, RunRow.reward_kind)
        .join(RunRow)
        .order_by(RunRow.created_at.desc(), HackingExampleRow.step.desc(), HackingExampleRow.id)
        .limit(limit)
    )
    if run_id is not None:
        query = query.where(HackingExampleRow.run_id == run_id)
    if kind is not None:
        query = query.where(HackingExampleRow.kind == kind)
    return [
        HackingExampleOut.model_validate(
            {**json.loads(row.example_json), "run_id": row.run_id, "reward_kind": reward_kind}
        )
        for row, reward_kind in session.execute(query)
    ]


def list_evals(session: Session) -> list[EvalSummary]:
    query = select(EvalRow.eval_json).join(RunRow).order_by(RunRow.created_at.desc())
    return [EvalSummary.model_validate_json(js) for js in session.scalars(query)]


def _training_run(session: Session, reward_kind: RewardKind) -> RunRow | None:
    """The newest run with a curve for this reward; a real GRPO run beats a toy one."""
    for kind in (RunKind.GRPO, RunKind.TOY_GRPO):
        query = (
            select(RunRow)
            .where(RunRow.kind == kind, RunRow.reward_kind == reward_kind, RunRow.curve.any())
            .order_by(RunRow.created_at.desc())
            .limit(1)
        )
        row = session.scalars(query).first()
        if row is not None:
            return row
    return None


def reward_comparison(session: Session) -> list[RewardComparisonRow]:
    rows = []
    for reward_kind in RewardKind:
        run = _training_run(session, reward_kind)
        if run is None:
            continue
        summary = RunSummary.model_validate_json(run.summary_json)
        curve = get_curve(session, run.id)
        hacking = summary.hacking
        rows.append(
            RewardComparisonRow(
                reward_kind=reward_kind,
                run_id=summary.id,
                kind=summary.kind,
                provenance=summary.provenance,
                steps=len(curve),
                first_reward=curve[0].mean_reward,
                final_reward=curve[-1].mean_reward,
                first_success=curve[0].success_rate,
                final_success=curve[-1].success_rate,
                hacking_rate=hacking.flagged / hacking.episodes
                if hacking and hacking.episodes
                else 0.0,
                diverged=hacking.diverged if hacking else False,
            )
        )
    return rows


def _eval(session: Session, role: EvalRole, run_id: str | None) -> EvalSummary | None:
    """The named run's evaluation, or else the newest one with this role."""
    query = select(EvalRow.eval_json)
    if run_id is not None:
        query = query.where(EvalRow.run_id == run_id)
    else:
        query = query.join(RunRow).where(EvalRow.role == role).order_by(RunRow.created_at.desc())
    js = session.scalars(query.limit(1)).first()
    return EvalSummary.model_validate_json(js) if js is not None else None


def cost_comparison(
    session: Session, *, policy_run: str | None = None, frontier_run: str | None = None
) -> CostComparison:
    policy = _eval(session, EvalRole.POLICY, policy_run)
    frontier = _eval(session, EvalRole.FRONTIER, frontier_run)
    if policy is None or frontier is None:
        return CostComparison(policy=policy, frontier=frontier)
    ours, theirs = policy.cost_per_resolved_usd, frontier.cost_per_resolved_usd
    return CostComparison(
        policy=policy,
        frontier=frontier,
        ratio=theirs / ours if ours is not None and theirs is not None and ours > 0 else None,
        success_delta=policy.success_rate - frontier.success_rate,
    )
