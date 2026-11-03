from fastapi import APIRouter, HTTPException

from app.core import run_service
from app.db.session import DbSession
from app.schemas.run import CurvePoint, RunSummary

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("")
def runs(session: DbSession) -> list[RunSummary]:
    return run_service.list_runs(session)


@router.get("/{run_id}")
def run(session: DbSession, run_id: str) -> RunSummary:
    summary = run_service.get_run(session, run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return summary


@router.get("/{run_id}/curve")
def curve(session: DbSession, run_id: str) -> list[CurvePoint]:
    run(session, run_id)
    return run_service.get_curve(session, run_id)
