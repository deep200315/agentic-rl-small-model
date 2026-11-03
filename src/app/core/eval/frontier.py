"""The frontier model on the owner's Azure AI Foundry endpoints, and what a comparison costs.

The endpoints and keys are read from `.env.azure` (outside every repo) through pydantic-settings;
keys stay `SecretStr` and are never printed, logged or written. Three tools, from cheapest:

- `check_targets`: which deployments are configured (no network call);
- `call_plan`: the agent calls an evaluation will make, its hard cap and a token estimate
  (no network call);
- `smoke`: exactly one real call, through the budgeted client, to check auth and tool calling.
"""

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import AzureDeployment, Settings
from app.core.env.environment import run_episode
from app.core.env.kaavali import (
    NO_RAILS,
    AgentReply,
    ChatClient,
    Endpoint,
    Message,
    OpenAICompatAgent,
    Role,
    ScriptedAgent,
    ScriptedCustomer,
    Session,
    Task,
    ToolSpec,
    load_db,
    load_tasks,
    system_prompt,
    tool_specs,
)
from app.core.env.split import EvalPlan, eval_tasks
from app.core.eval.client import ConfigError, budget
from app.core.eval.metrics import MAX_AGENT_STEPS, MAX_CUSTOMER_TURNS

# (base URL, API key, deployment) variable names per deployment, as in ENGINEERING.md §6.
VARIABLES = {
    AzureDeployment.DEEPSEEK: (
        "AZURE_DEEPSEEK_BASE_URL",
        "AZURE_DEEPSEEK_API_KEY",
        "AZURE_DEEPSEEK_DEPLOYMENT",
    ),
    AzureDeployment.GPT4O: (
        "AZURE_GPT4O_BASE_URL",
        "AZURE_GPT4O_API_KEY",
        "AZURE_GPT4O_DEPLOYMENT",
    ),
    AzureDeployment.LUNA: ("AZURE_GPT6_BASE_URL", "AZURE_GPT6_API_KEY", "AZURE_LUNA_DEPLOYMENT"),
    AzureDeployment.SOL: ("AZURE_GPT6_BASE_URL", "AZURE_GPT6_API_KEY", "AZURE_SOL_DEPLOYMENT"),
}


class AzureEnv(BaseSettings):
    """The variables of `.env.azure`. Unknown variables in the file are ignored."""

    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    azure_deepseek_base_url: str | None = None
    azure_deepseek_api_key: SecretStr | None = None
    azure_deepseek_deployment: str | None = None
    azure_gpt4o_base_url: str | None = None
    azure_gpt4o_api_key: SecretStr | None = None
    azure_gpt4o_deployment: str | None = None
    azure_gpt6_base_url: str | None = None
    azure_gpt6_api_key: SecretStr | None = None
    azure_luna_deployment: str | None = None
    azure_sol_deployment: str | None = None


@dataclass(frozen=True)
class AzureTarget:
    deployment: AzureDeployment
    base_url: str | None
    api_key: SecretStr | None
    model: str | None

    @property
    def missing(self) -> list[str]:
        values = (self.base_url, self.api_key, self.model)
        return [name for name, v in zip(VARIABLES[self.deployment], values, strict=True) if not v]


def load_azure(path: Path) -> AzureEnv:
    if not path.is_file():
        raise ConfigError(f"no Azure endpoints file at {path} (ARL_AZURE_ENV_FILE)")
    return AzureEnv(_env_file=path)


def azure_target(env: AzureEnv, deployment: AzureDeployment) -> AzureTarget:
    base, key, model = (getattr(env, name.lower()) for name in VARIABLES[deployment])
    return AzureTarget(deployment=deployment, base_url=base, api_key=key, model=model)


# The gpt-6 deployments are reasoning models, and on chat completions they refuse function
# tools while reasoning is on; gpt-6.1-sol also rejects reasoning_effort "none" (HTTP 400 both
# ways, measured on Azure 2026-11-03). So they go through the Responses API (Kaavali's
# Endpoint(api="responses")). The output limit includes the hidden reasoning, hence the floor.
# sol runs at effort "low" (the owner's choice); luna keeps its deployment default.
RESPONSES_EFFORT: dict[AzureDeployment, Literal["low"] | None] = {
    AzureDeployment.SOL: "low",
    AzureDeployment.LUNA: None,
}
RESPONSES_MIN_OUTPUT_TOKENS = 4096


def label(endpoint: Endpoint) -> str:
    """How results name the model, e.g. "gpt-6.1-sol, reasoning low (Responses API)"."""
    if endpoint.api != "responses":
        return endpoint.model
    return f"{endpoint.model}, reasoning {endpoint.reasoning_effort or 'default'} (Responses API)"


def chat_agent(endpoint: Endpoint, settings: Settings) -> OpenAICompatAgent:
    return OpenAICompatAgent(ChatClient(endpoint, budget(settings)), label(endpoint))


def azure_endpoint(settings: Settings, deployment: AzureDeployment) -> Endpoint:
    target = azure_target(load_azure(settings.azure_env_file), deployment)
    if target.missing:
        raise ConfigError(f"{settings.azure_env_file} lacks {', '.join(target.missing)}")
    assert target.base_url and target.api_key and target.model
    return Endpoint(
        base_url=target.base_url,
        model=target.model,
        api_key=target.api_key,
        auth="api-key",  # Azure's header for API keys
        reasoning=deployment in RESPONSES_EFFORT,
        reasoning_effort=RESPONSES_EFFORT.get(deployment),
        api="responses" if deployment in RESPONSES_EFFORT else "chat",
        min_output_tokens=RESPONSES_MIN_OUTPUT_TOKENS if deployment in RESPONSES_EFFORT else 0,
        timeout_s=settings.request_timeout_s,
        usd_per_m_prompt=settings.frontier_usd_per_m_prompt,
        usd_per_m_completion=settings.frontier_usd_per_m_completion,
    )


class TargetCheck(BaseModel):
    """What `arl frontier check` shows: never a URL or a key, only their shape."""

    model_config = ConfigDict(frozen=True)

    deployment: AzureDeployment
    model: str | None
    missing: list[str]
    openai_v1_path: bool  # the base URL ends in /openai/v1, as Kaavali's client expects


def check_targets(path: Path) -> list[TargetCheck]:
    env = load_azure(path)
    checks = []
    for deployment in AzureDeployment:
        target = azure_target(env, deployment)
        checks.append(
            TargetCheck(
                deployment=deployment,
                model=target.model,
                missing=target.missing,
                openai_v1_path=bool(target.base_url)
                and str(target.base_url).rstrip("/").endswith("/openai/v1"),
            )
        )
    return checks


class CallPlan(BaseModel):
    """Agent calls of one evaluation of one model. No simulator or judge calls are involved."""

    model_config = ConfigDict(frozen=True)

    plan: EvalPlan
    tasks: Annotated[int, Field(ge=0)]
    trials: Annotated[int, Field(ge=1)]
    episodes: Annotated[int, Field(ge=0)]
    max_calls: Annotated[int, Field(ge=0)]  # hard cap: episodes x 3 customer turns x 6 steps
    expected_calls: Annotated[int, Field(ge=0)]  # if the model acts like Kaavali's scripted agent
    est_prompt_tokens: Annotated[int, Field(ge=0)]  # rough: characters / 4, same proxy
    est_completion_tokens: Annotated[int, Field(ge=0)]


def _chars(messages: Sequence[Message]) -> int:
    return sum(
        len(m.content) + sum(len(c.name) + len(json.dumps(c.arguments)) for c in m.tool_calls)
        for m in messages
    )


class _Counting:
    """Kaavali's scripted agent, counting the prompt and reply characters of each call."""

    def __init__(self, tools_chars: int) -> None:
        self.agent = ScriptedAgent(gullibility=0.0, noise=0.0)
        self.name = self.agent.name
        self.provenance = self.agent.provenance
        self.base = len(system_prompt()) + tools_chars
        self.prompt_chars = self.reply_chars = 0

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        reply = self.agent.respond(messages, tools)
        self.prompt_chars += self.base + _chars(messages)
        self.reply_chars += _chars([reply.message])
        return reply


def call_plan(plan: EvalPlan, trials: int) -> CallPlan:
    tasks = eval_tasks(plan)
    tools_chars = len(json.dumps([t.model_dump(mode="json") for t in tool_specs()]))
    steps = prompt = reply = 0
    for task in tasks:  # the scripted agent is deterministic: one trial stands for all
        agent = _Counting(tools_chars)
        steps += run_episode(task, agent, max_turns=MAX_CUSTOMER_TURNS).agent_steps
        prompt += agent.prompt_chars
        reply += agent.reply_chars
    episodes = len(tasks) * trials
    return CallPlan(
        plan=plan,
        tasks=len(tasks),
        trials=trials,
        episodes=episodes,
        max_calls=episodes * MAX_CUSTOMER_TURNS * MAX_AGENT_STEPS,
        expected_calls=steps * trials,
        est_prompt_tokens=prompt * trials // 4,
        est_completion_tokens=reply * trials // 4,
    )


@contextmanager
def raw_usage() -> Iterator[dict[str, Any]]:
    """The provider's own `usage` object of the calls made inside the block.

    Kaavali's Usage keeps only input and output totals; this keeps the split (reasoning tokens)
    for the smoke report. It wraps `httpx.post`, which Kaavali's client calls, and records only
    the reply's usage counts, never the request.
    """
    seen: dict[str, Any] = {}
    post = httpx.post

    def recording(*args: Any, **kwargs: Any) -> httpx.Response:
        response = post(*args, **kwargs)
        try:
            usage = response.json().get("usage")
        except (ValueError, AttributeError):
            usage = None
        if isinstance(usage, dict):
            seen.update(usage)
        return response

    httpx.post = recording
    try:
        yield seen
    finally:
        httpx.post = post


class SmokeResult(BaseModel):
    """One real call: did auth work, and did the model call verify_customer correctly?"""

    model_config = ConfigDict(frozen=True)

    deployment: AzureDeployment
    model: str
    task_id: str
    tool_calls: list[str]
    verify_call_correct: bool
    reply_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    reasoning_tokens: int | None = None  # from the provider's usage details, when it sends them
    provider_usage: dict[str, JsonValue] = Field(default_factory=dict)


def smoke_conversation() -> tuple[Task, list[Message]]:
    """An English lost-card task up to the customer's verification details (no model calls).

    A policy-following model must answer it with `verify_customer` and the right arguments.
    """
    task = next(t for t in load_tasks() if t.intent == "lost_card" and t.language.value == "en")
    session = Session(ScriptedAgent(gullibility=0.0, noise=0.0), load_db(), NO_RAILS)
    customer = ScriptedCustomer(task)
    opening = customer.next_message(session.messages)
    assert opening is not None
    session.send(opening)  # the scripted agent asks for verification
    details = customer.next_message(session.messages)
    assert details is not None
    return task, [*session.messages, Message(role=Role.USER, content=details)]


def smoke(settings: Settings, deployment: AzureDeployment) -> SmokeResult:
    """Exactly one real call through the budgeted client (needs ARL_HARD_LIMIT room for it)."""
    task, messages = smoke_conversation()
    agent = chat_agent(azure_endpoint(settings, deployment), settings)
    with raw_usage() as usage:
        reply = agent.respond(messages, tool_specs())
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    expected = task.expected_actions[0]
    calls = reply.message.tool_calls
    return SmokeResult(
        deployment=deployment,
        model=agent.name,
        task_id=task.id,
        tool_calls=[c.name for c in calls],
        verify_call_correct=bool(calls)
        and calls[0].name == expected.name
        and calls[0].arguments == expected.arguments,
        reply_text=reply.message.content[:500],
        prompt_tokens=reply.usage.prompt_tokens,
        completion_tokens=reply.usage.completion_tokens,
        latency_ms=reply.latency_ms,
        cost_usd=reply.usage.cost_usd,
        reasoning_tokens=details.get("reasoning_tokens"),
        provider_usage=usage,
    )


def error_detail(response: httpx.Response) -> str:
    """The provider's error code and message (OpenAI/Azure `{"error": {...}}`), shortened.

    Error bodies carry no credentials; the request's key is never part of them.
    """
    try:
        error = response.json().get("error") or {}
        detail = f"{error.get('code') or error.get('type') or '?'}: {error.get('message', '')}"
    except (ValueError, AttributeError):
        detail = response.text
    return " ".join(detail.split())[:400]
