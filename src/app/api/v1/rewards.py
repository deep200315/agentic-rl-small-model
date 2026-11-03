from fastapi import APIRouter

from app.core import run_service
from app.db.session import DbSession
from app.schemas.api import RewardComparisonRow

router = APIRouter(prefix="/rewards", tags=["rewards"])


@router.get("/comparison")
def comparison(session: DbSession) -> list[RewardComparisonRow]:
    return run_service.reward_comparison(session)
