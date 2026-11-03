"""The frontier model on the owner's Azure AI Foundry endpoints, and what a comparison costs.

The endpoints and keys are read from `.env.azure` (outside every repo) through pydantic-settings;
keys stay `SecretStr` and are never printed, logged or written. Three tools, from cheapest:

- `check_targets`: which deployments are configured (no network call);
- `call_plan`: the agent calls an evaluation will make, its hard cap and a token estimate
  (no network call);
- `smoke`: exactly one real call, through the budgeted client, to check auth and tool calling.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from runlog import SCHEMA_VERSION, ItemRecord, ModelRef, Tokens, ToolCall

from app.config import AzureDeployment, Settings
from app.core.env.environment import run_episode
from app.core.env.kaavali import (
    NO_RAILS,
    AgentReply,
    BudgetExceededError,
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
from app.core.eval.azure_env import VARIABLES, AzureEnv
from app.core.eval.client import ConfigError, budget, chat_client
from app.core.eval.metrics import MAX_AGENT_STEPS, MAX_CUSTOMER_TURNS
from app.core.runlog_io import (
    Recorder,
    dataset_info,
    episode_item,
    frontier_prices,
    open_run,
    provider_error,
)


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


def chat_agent(
    endpoint: Endpoint, settings: Settings, recorder: Recorder | None = None
) -> OpenAICompatAgent:
    client = chat_client(endpoint, settings, recorder, provider="azure")
    return OpenAICompatAgent(client, label(endpoint))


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


class SmokeResult(BaseModel):
    """One real call: did auth work, and did the model call verify_customer correctly?"""

    model_config = ConfigDict(frozen=True)

    deployment: AzureDeployment
    model: str
    task_id: str
    tool_calls: list[str]
    tool_call_arguments: list[str]  # JSON, one per tool call
    verify_call_correct: bool
    reply_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    cached_tokens: int  # input served from the provider's prompt cache
    reasoning_tokens: int  # hidden reasoning, already inside completion_tokens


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


def smoke(
    settings: Settings, deployment: AzureDeployment, recorder: Recorder | None = None
) -> SmokeResult:
    """Exactly one real call through the budgeted client (needs ARL_HARD_LIMIT room for it)."""
    task, messages = smoke_conversation()
    agent = chat_agent(azure_endpoint(settings, deployment), settings, recorder)
    reply = agent.respond(messages, tool_specs())
    expected = task.expected_actions[0]
    calls = reply.message.tool_calls
    return SmokeResult(
        deployment=deployment,
        model=agent.name,
        task_id=task.id,
        tool_calls=[c.name for c in calls],
        tool_call_arguments=[json.dumps(c.arguments) for c in calls],
        verify_call_correct=bool(calls)
        and calls[0].name == expected.name
        and calls[0].arguments == expected.arguments,
        reply_text=reply.message.content[:500],
        prompt_tokens=reply.usage.prompt_tokens,
        completion_tokens=reply.usage.completion_tokens,
        latency_ms=reply.latency_ms,
        cost_usd=reply.usage.cost_usd,
        cached_tokens=reply.usage.cached_tokens,
        reasoning_tokens=reply.usage.reasoning_tokens,
    )


def smoke_item(task: Task, arm: str, result: SmokeResult | None, error: str | None) -> ItemRecord:
    """The smoke conversation as one item record: the expected call, and what came back."""
    expected = task.expected_actions[0]
    calls = zip(result.tool_calls, result.tool_call_arguments, strict=True) if result else ()
    return ItemRecord(
        schema_version=SCHEMA_VERSION,
        item_id=task.id,
        arm=arm,
        input=task.opening,
        reference=json.dumps(expected.model_dump(mode="json")),
        output=result.reply_text if result else None,
        tool_calls=[ToolCall(name=n, arguments=a) for n, a in calls],
        metrics={"verify_call_correct": bool(result and result.verify_call_correct)},
        n_calls=1,
        tokens=Tokens(
            input=result.prompt_tokens,
            cached_input=result.cached_tokens,
            output=result.completion_tokens,
            reasoning=result.reasoning_tokens,
        )
        if result
        else Tokens(),
        latency_ms=round(result.latency_ms, 3) if result else None,
        error=error,
    )


def recorded_smoke(settings: Settings, deployment: AzureDeployment) -> tuple[SmokeResult, Path]:
    """`smoke` inside a runlog run (experiment `frontier-smoke`): one call, one item.

    A failed call still leaves a valid run (status failed) with its call and item records.
    """
    endpoint = azure_endpoint(settings, deployment)  # settings are checked before a run opens
    ledger = budget(settings)
    used = ledger.load().calls_used
    if used >= settings.hard_limit:
        raise BudgetExceededError(f"HARD_LIMIT reached: {used}/{settings.hard_limit}")
    arm = label(endpoint)
    task, _ = smoke_conversation()
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-frontier-smoke-{deployment.value}"
    config = {
        "deployment": deployment.value,
        **endpoint.model_dump(mode="json", exclude={"api_key", "base_url"}),
    }
    with open_run(
        settings,
        ledger,
        experiment="frontier-smoke",
        run_id=run_id,
        config=config,
        models={"agent": ModelRef(provider="azure", deployment=endpoint.model)},
        dataset=dataset_info([task], "kaavali-smoke-conversation"),
        prices=frontier_prices(settings, endpoint.model),
    ) as recorder:
        with episode_item(task.id, arm):
            try:
                result = smoke(settings, deployment, recorder)
            except httpx.HTTPStatusError as exc:
                error = f"HTTP {exc.response.status_code} {provider_error(exc.response)}"
                recorder.run.add_item(smoke_item(task, arm, None, error))
                raise
            except Exception as exc:
                recorder.run.add_item(smoke_item(task, arm, None, type(exc).__name__))
                raise
        recorder.run.add_item(smoke_item(task, arm, result, None))
    return result, recorder.run.dir
