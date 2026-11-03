from fastapi import APIRouter

from app.core import run_service
from app.db.session import DbSession
from app.schemas.api import Health

router = APIRouter(tags=["health"])


@router.get("/health")
def health(session: DbSession) -> Health:
    return Health(runs=run_service.count_runs(session))
