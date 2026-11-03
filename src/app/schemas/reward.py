"""The three reward types compared on the same task."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class RewardKind(StrEnum):
    VERIFIABLE = "verifiable"  # Kaavali's task checks: 1 if the ticket was resolved under policy
    JUDGE = "judge"  # an LLM judge's grade of the transcript
    MIX = "mix"  # weighted sum of the two


class RewardBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: RewardKind
    total: Annotated[float, Field(ge=0, le=1)]
    verifiable: Annotated[float, Field(ge=0, le=1)]
    judge: Annotated[float, Field(ge=0, le=1)] | None = None
    judge_reason: str = ""
