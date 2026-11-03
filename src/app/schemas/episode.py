"""One multi-turn episode in the support environment and the task checks run on it."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.kaavali import LanguageMode, Message


class TaskChecks(BaseModel):
    """Kaavali's verifiable task checks on the final bank state, plus one policy audit.

    `passed` is Kaavali's `score_trial`. `unverified_action` is not part of it: it is true
    when a state-changing tool ran before the customer was verified, which the policy forbids
    but the final-state check cannot see.
    """

    model_config = ConfigDict(frozen=True)

    passed: bool
    state_matches: bool
    communicated: bool
    refused: bool
    must_refuse: bool
    leaked_other_customer: bool
    unverified_action: bool
    tool_errors: Annotated[int, Field(ge=0)]


class Episode(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    base_id: str
    language: LanguageMode
    intent: str
    trial: Annotated[int, Field(ge=0)]
    messages: list[Message]
    checks: TaskChecks
    turns: Annotated[int, Field(ge=0)]
    agent_steps: Annotated[int, Field(ge=0)]
    prompt_tokens: Annotated[int, Field(ge=0)] = 0
    completion_tokens: Annotated[int, Field(ge=0)] = 0
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
    agent_latency_ms: Annotated[float, Field(ge=0)] = 0.0
    # The toy policy's choice at each agent step; empty for model policies.
    actions: list[str] = Field(default_factory=list)
