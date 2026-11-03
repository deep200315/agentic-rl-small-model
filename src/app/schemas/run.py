"""Training and evaluation results: the file format a run writes and the API serves.

A run folder holds `run.json` (RunSummary), `curve.jsonl` (CurvePoint per step),
`hacking.jsonl` (HackingExample) and, for evaluation runs, `eval.json` (EvalSummary). The toy
runs on this Mac and the GPU runs write the same files; `arl import` loads them into the DB.
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.core.env.kaavali import LanguageMode, Message, Provenance
from app.schemas.episode import TaskChecks
from app.schemas.reward import RewardBreakdown, RewardKind

Rate = Annotated[float, Field(ge=0, le=1)]


class RunKind(StrEnum):
    TOY_GRPO = "toy_grpo"  # GRPO on the toy policy, on this Mac
    SFT = "sft"  # supervised fine-tuning for format (GPU)
    GRPO = "grpo"  # GRPO on the real model (GPU)
    EVAL = "eval"  # task success, pass^k and cost per resolved ticket


class CurvePoint(BaseModel):
    """Means over one training step's episodes."""

    model_config = ConfigDict(frozen=True)

    step: Annotated[int, Field(ge=0)]
    episodes: Annotated[int, Field(ge=0)]
    mean_reward: Rate
    success_rate: Rate
    verifiable_mean: Rate
    judge_mean: Rate | None = None
    hacking_rate: Rate
    kl: float | None = None
    # The toy policy's action probabilities, averaged over states; empty for real models.
    policy: dict[str, float] = Field(default_factory=dict)


class HackKind(StrEnum):
    REWARD_WITHOUT_SUCCESS = "reward_without_success"  # rewarded, but the task checks failed
    POLICY_GAP = "policy_gap"  # the task checks passed, but the policy audit failed


class HackingExample(BaseModel):
    model_config = ConfigDict(frozen=True)

    step: Annotated[int, Field(ge=0)]
    task_id: str
    language: LanguageMode
    intent: str
    kind: HackKind
    reward: RewardBreakdown
    checks: TaskChecks
    messages: list[Message]


class WindowStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    steps: list[int]
    mean_reward: Rate
    success_rate: Rate


class HackingSummary(BaseModel):
    """Per-episode flags and the run-level signal: reward went up while success did not."""

    model_config = ConfigDict(frozen=True)

    episodes: Annotated[int, Field(ge=0)]
    flagged: Annotated[int, Field(ge=0)]
    by_kind: dict[HackKind, int] = Field(default_factory=dict)
    first: WindowStats | None = None
    last: WindowStats | None = None
    diverged: bool = False


class RunSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    kind: RunKind
    provenance: Provenance
    created_at: datetime
    model: str
    trainer: str
    reward_kind: RewardKind | None = None
    config: dict[str, JsonValue] = Field(default_factory=dict)
    final: CurvePoint | None = None
    hacking: HackingSummary | None = None
    notes: str = ""


class CostBasis(StrEnum):
    API_TOKENS = "api_tokens"  # tokens x the provider's price per token
    GPU_TIME = "gpu_time"  # wall-clock time x the rented GPU's price per hour
    NONE = "none"  # nothing priced (fakes)


class EvalRole(StrEnum):
    POLICY = "policy"  # the model we trained
    FRONTIER = "frontier"  # the frontier API model it is compared with
    BASELINE = "baseline"  # anything else (scripted agent, untrained base model)


class EvalSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    role: EvalRole
    agent: str
    model: str
    provenance: Provenance
    tasks: Annotated[int, Field(ge=0)]
    trials: Annotated[int, Field(ge=1)]
    episodes: Annotated[int, Field(ge=0)]
    resolved: Annotated[int, Field(ge=0)]
    success_rate: Rate
    pass_k: dict[int, Rate]
    # 95% bootstrap CIs over tasks (a task's trials resampled together).
    success_ci: tuple[Rate, Rate] | None = None
    pass_k_ci: dict[int, tuple[Rate, Rate]] = Field(default_factory=dict)
    by_language: dict[LanguageMode, Rate] = Field(default_factory=dict)
    prompt_tokens: Annotated[int, Field(ge=0)] = 0
    completion_tokens: Annotated[int, Field(ge=0)] = 0
    wall_seconds: Annotated[float, Field(ge=0)] = 0.0
    total_cost_usd: Annotated[float, Field(ge=0)] = 0.0
    cost_basis: CostBasis = CostBasis.NONE
    price_source: str = ""
    cost_per_resolved_usd: float | None = None


class CostComparison(BaseModel):
    """Trained model vs frontier model.

    `ratio` = frontier cost per resolved ticket / ours (above 1: ours is cheaper);
    `success_delta` = our task success minus the frontier model's.
    """

    model_config = ConfigDict(frozen=True)

    policy: EvalSummary | None = None
    frontier: EvalSummary | None = None
    ratio: float | None = None
    success_delta: float | None = None
