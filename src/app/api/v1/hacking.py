from typing import Annotated

from fastapi import APIRouter, Query

from app.core import run_service
from app.db.session import DbSession
from app.schemas.api import HackingExampleOut
from app.schemas.run import HackKind

router = APIRouter(prefix="/hacking", tags=["hacking"])


@router.get("")
def hacking(
    session: DbSession,
    run_id: str | None = None,
    kind: HackKind | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[HackingExampleOut]:
    return run_service.list_hacking(session, run_id=run_id, kind=kind, limit=limit)
