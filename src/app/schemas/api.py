"""Response shapes that only the API needs (the rest are the run-file schemas)."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.kaavali import Provenance
from app.schemas.reward import RewardKind
from app.schemas.run import HackingExample, Rate, RunKind


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    runs: Annotated[int, Field(ge=0)]


class HackingExampleOut(HackingExample):
    run_id: str
    reward_kind: RewardKind | None = None


class RewardComparisonRow(BaseModel):
    """The latest training run for one reward type: did reward and task success move together?"""

    model_config = ConfigDict(frozen=True)

    reward_kind: RewardKind
    run_id: str
    kind: RunKind
    provenance: Provenance
    steps: Annotated[int, Field(ge=0)]
    first_reward: Rate
    final_reward: Rate
    first_success: Rate
    final_success: Rate
    hacking_rate: Rate  # flagged episodes / all episodes in the run
    diverged: bool
