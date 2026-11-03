from fastapi import APIRouter

from app.core import run_service
from app.db.session import DbSession
from app.schemas.run import CostComparison, EvalSummary

router = APIRouter(tags=["costs"])


@router.get("/evals")
def evals(session: DbSession) -> list[EvalSummary]:
    return run_service.list_evals(session)


@router.get("/costs/comparison")
def comparison(
    session: DbSession, policy_run: str | None = None, frontier_run: str | None = None
) -> CostComparison:
    return run_service.cost_comparison(session, policy_run=policy_run, frontier_run=frontier_run)
