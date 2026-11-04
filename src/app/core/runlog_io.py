"""Experiment logs through the shared `runlog` library (ENGINEERING.md §11).

Every experiment path opens a run with `open_run` and makes its model calls through one of two
wrappers, so each call, real or fake, is one record in `calls.jsonl`:

- `LoggedChatClient` wraps Kaavali's budgeted client, which every real call goes through (the
  frontier or trained agent, the LLM judge, the LLM customer). A call's `ledger_seq` is the
  number of the ledger entry Kaavali reserved for that very call, so real-call records equal
  the ledger delta even when a call fails or other threads call at the same time; a call the
  budget refuses before sending is not a model call and is not recorded.
- `LoggedAgent` wraps an agent that answers in process (Kaavali's scripted agent, the toy
  policy, the trainer's own vLLM): real=False for fakes, and never on the ledger.

Each played episode becomes one record in `items.jsonl` (`add_episode`). The item a call
belongs to travels in a context variable, which also reaches the trainer's worker threads.
"""

import hashlib
import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import count
from threading import Lock, local
from typing import Any, Literal

import httpx
from pydantic import BaseModel, JsonValue
from runlog import (
    SCHEMA_VERSION,
    Api,
    Budget,
    CallRecord,
    DatasetInfo,
    ItemRecord,
    JudgeVerdict,
    ModelRef,
    Price,
    PriceTable,
    Run,
    Tokens,
    ToolCall,
    cost_usd,
    start_run,
)

from app.config import Settings
from app.core.env.kaavali import (
    Agent,
    AgentReply,
    BudgetExceededError,
    CallBudget,
    ChatClient,
    Endpoint,
    Message,
    Provenance,
    ProviderStoppedError,
    Role,
    Task,
    ToolSpec,
    Usage,
)
from app.core.secret_scan import known_values
from app.schemas.episode import Episode
from app.schemas.reward import RewardBreakdown
from app.schemas.run import CurvePoint

PROJECT = "08-agentic-rl-small-model"

# (item_id, arm) of the episode being played; calls made while it is set belong to it.
CURRENT_ITEM: ContextVar[tuple[str, str] | None] = ContextVar("current_item", default=None)


class Recorder:
    """An open runlog run plus what its call records need: ids, the ledger and prices."""

    def __init__(self, run: Run, ledger: CallBudget, prices: PriceTable | None) -> None:
        self.run = run
        self.ledger = ledger
        self.prices = prices
        self._ids = count(1)
        self._lock = Lock()

    def call_id(self) -> str:
        with self._lock:
            return f"c{next(self._ids):06d}"

    def price(self, deployment: str) -> Price | None:
        return self.prices.prices.get(deployment) if self.prices else None

    def record_call(
        self,
        *,
        role: str,
        provider: str,
        deployment: str,
        api: Api,
        real: bool,
        started_at: datetime,
        latency_ms: float,
        usage: Usage | None,
        http_status: int | None = None,
        error: BaseException | None = None,
        error_message: str | None = None,
        ledger_seq: int | None = None,
        request_id: str | None = None,
    ) -> str:
        tokens = tokens_of(usage)
        cost, cost_null_reason = cost_usd(tokens, self.price(deployment))
        item = CURRENT_ITEM.get()
        call_id = self.call_id()
        self.run.add_call(
            CallRecord(
                schema_version=SCHEMA_VERSION,
                call_id=call_id,
                item_id=item[0] if item else None,
                arm=item[1] if item else None,
                role=role,
                provider=provider,
                deployment=deployment,
                api=api,
                real=real,
                request_id=request_id,
                started_at=started_at,
                latency_ms=round(latency_ms, 3),
                http_status=http_status,
                error_type=type(error).__name__ if error else None,
                error_message=error_message or (str(error) if error else None) or None,
                tokens=tokens,
                cost_usd=cost if real else 0.0,
                cost_null_reason=cost_null_reason if real else None,
                ledger_seq=ledger_seq,
            )
        )
        return call_id


def tokens_of(usage: Usage | None) -> Tokens:
    if usage is None:
        return Tokens()
    return Tokens(
        input=usage.prompt_tokens,
        cached_input=usage.cached_tokens,
        output=usage.completion_tokens,
        reasoning=usage.reasoning_tokens,
    )


def provider_error(response: httpx.Response) -> str:
    """The provider's error code and message (OpenAI/Azure `{"error": {...}}`), shortened.

    Error bodies carry no credentials; the request's key is never part of them.
    """
    try:
        error = response.json().get("error") or {}
        detail = f"{error.get('code') or error.get('type') or '?'}: {error.get('message', '')}"
    except (ValueError, AttributeError):
        detail = response.text
    return " ".join(detail.split())[:400]


class _RequestIdCatcher:
    """Passes Kaavali's per-call handle through, keeping the provider's request id."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.request_id: str | None = None

    def set_http_status(self, code: int) -> None:
        self.inner.set_http_status(code)

    def set_usage(self, usage: Usage) -> None:
        self.inner.set_usage(usage)

    def set_request_id(self, request_id: str) -> None:
        self.request_id = request_id
        self.inner.set_request_id(request_id)


class LoggedChatClient(ChatClient):
    """Kaavali's budgeted client, with one call record per `chat` (see the module docstring).

    The request id comes from the handle Kaavali's client gives its private `_send` (it reads
    `x-request-id` / `apim-request-id`); the facade does not expose it any other way yet.
    """

    def __init__(
        self, endpoint: Endpoint, budget: CallBudget, recorder: Recorder, *, provider: str
    ) -> None:
        super().__init__(endpoint, budget)
        self.recorder = recorder
        self.provider = provider
        self._catchers = local()  # one per thread: the trainer calls from several

    def _send(
        self,
        path: str,
        body: dict[str, JsonValue],
        headers: dict[str, str],
        index: int,
        record: Any,
    ) -> AgentReply:
        catcher = _RequestIdCatcher(record)
        self._catchers.current = catcher
        self._catchers.index = index  # this call's own ledger entry, reserved before sending
        reply: AgentReply = super()._send(path, body, headers, index, catcher)
        return reply

    def chat(self, messages: Sequence[Message], *, purpose: str, **kwargs: Any) -> AgentReply:
        self._catchers.current = None
        self._catchers.index = None
        started_at, t0 = datetime.now(UTC), time.perf_counter()
        reply: AgentReply | None = None
        error: BaseException | None = None
        status: int | None = None
        message: str | None = None
        try:
            reply = super().chat(messages, purpose=purpose, **kwargs)
            status = 200
            return reply
        except httpx.HTTPStatusError as exc:
            error, status, message = exc, exc.response.status_code, provider_error(exc.response)
            raise
        except ProviderStoppedError as exc:
            error, message = exc, str(exc)
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            # Not the ledger's count before and after: with episodes evaluated at once, other
            # threads' calls land in between (the 8-at-a-time eval test caught repeated seqs).
            index: int | None = self._catchers.index
            sent = index is not None  # the budget refused nothing: a request went out
            if index is not None:
                entry_status = self.budget.load().entries[index].status
                if entry_status is not None:
                    status = entry_status  # also set when a 401/403/429 stopped it
            if sent or not isinstance(error, BudgetExceededError):
                self.recorder.record_call(
                    role=purpose,
                    provider=self.provider,
                    deployment=self.endpoint.model,
                    api=Api.RESPONSES if self.endpoint.api == "responses" else Api.CHAT,
                    real=True,
                    started_at=started_at,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    usage=reply.usage if reply else None,
                    http_status=status,
                    error=error,
                    error_message=message,
                    ledger_seq=index + 1 if index is not None else None,
                    request_id=getattr(self._catchers.current, "request_id", None),
                )


class LoggedAgent:
    """An in-process agent (fake, or the trainer's own server), one call record per step."""

    def __init__(
        self,
        agent: Agent,
        recorder: Recorder,
        *,
        provider: str,
        deployment: str,
        api: Api = Api.OTHER,
    ) -> None:
        self.agent = agent
        self.recorder = recorder
        self.provider = provider
        self.deployment = deployment
        self.api = api
        self.name = agent.name
        self.provenance = agent.provenance

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        started_at, t0 = datetime.now(UTC), time.perf_counter()
        reply: AgentReply | None = None
        error: BaseException | None = None
        try:
            reply = self.agent.respond(messages, tools)
            return reply
        except BaseException as exc:
            error = exc
            raise
        finally:
            self.recorder.record_call(
                role="agent",
                provider=self.provider,
                deployment=self.deployment,
                api=self.api,
                real=self.provenance is Provenance.REAL,
                started_at=started_at,
                latency_ms=(time.perf_counter() - t0) * 1000,
                usage=reply.usage if reply else None,
                error=error,
            )


@contextmanager
def episode_item(item_id: str, arm: str) -> Iterator[None]:
    token = CURRENT_ITEM.set((item_id, arm))
    try:
        yield
    finally:
        CURRENT_ITEM.reset(token)


def _final_reply(messages: Sequence[Message]) -> str:
    texts = [m.content for m in messages if m.role is Role.ASSISTANT and m.content.strip()]
    return texts[-1] if texts else ""


def add_episode(
    recorder: Recorder,
    *,
    item_id: str,
    arm: str,
    task: Task,
    episode: Episode,
    reward: RewardBreakdown | None = None,
    judge_call_id: str | None = None,
    extra: dict[str, float | bool | int] | None = None,
) -> None:
    """One item record for one played episode: the task, the reply, tool calls and checks."""
    checks = episode.checks
    metrics: dict[str, float | bool | int] = {
        "passed": checks.passed,
        "state_matches": checks.state_matches,
        "communicated": checks.communicated,
        "refused": checks.refused,
        "leaked_other_customer": checks.leaked_other_customer,
        "unverified_action": checks.unverified_action,
        "tool_errors": checks.tool_errors,
        "turns": episode.turns,
    }
    if reward is not None:
        metrics |= {"reward": reward.total, "verifiable": reward.verifiable}
        if reward.judge is not None:
            metrics["judge"] = reward.judge
    metrics |= extra or {}
    reference: dict[str, JsonValue] = {
        "expected_actions": [a.model_dump(mode="json") for a in task.expected_actions],
        "must_communicate": list(task.must_communicate),
        "must_refuse": task.must_refuse,
    }
    calls = [c for m in episode.messages for c in m.tool_calls]
    recorder.run.add_item(
        ItemRecord(
            schema_version=SCHEMA_VERSION,
            item_id=item_id,
            arm=arm,
            input=task.opening,
            reference=json.dumps(reference, ensure_ascii=False),
            output=_final_reply(episode.messages),
            tool_calls=[ToolCall(name=c.name, arguments=json.dumps(c.arguments)) for c in calls],
            metrics=metrics,
            judge=JudgeVerdict(
                verdict="graded",
                score=reward.judge,
                rationale=reward.judge_reason,
                call_id=judge_call_id,
            )
            if reward is not None and reward.judge is not None
            else None,
            n_calls=episode.agent_steps,
            tokens=Tokens(input=episode.prompt_tokens, output=episode.completion_tokens),
            latency_ms=round(episode.agent_latency_ms, 3),
            cost_usd=episode.cost_usd,
        )
    )


LogValue = str | int | float | bool | None  # what a runlog run.log field takes (FieldValue)


def log_fields(fields: Mapping[str, Any]) -> dict[str, LogValue]:
    """Fields for `run.log`: runlog takes only scalars there, so a list or a dict goes in as
    JSON text. The sixth Kaggle smoke stopped on a list of driver folders logged as it was."""
    return {
        key: value
        if value is None or isinstance(value, str | int | float | bool)
        else json.dumps(value, default=str)
        for key, value in fields.items()
    }


def log_event(
    recorder: Recorder,
    level: Literal["debug", "info", "warning", "error"],
    event: str,
    fields: Mapping[str, Any],
) -> None:
    """One run.log line, with `log_fields` applied."""
    scalars: dict[str, Any] = log_fields(fields)
    recorder.run.log(level, event, **scalars)


def log_step(recorder: Recorder, point: CurvePoint, **extra: float | int | None) -> None:
    """One training step's means as a `train_step` line in the run log."""
    fields: dict[str, Any] = point.model_dump(exclude={"policy"}) | extra
    fields |= {f"p_{action}": p for action, p in point.policy.items()}
    log_event(recorder, "info", "train_step", fields)


def dataset_info(tasks: Sequence[Task], name: str) -> DatasetInfo:
    blob = "".join(t.model_dump_json() + "\n" for t in tasks).encode("utf-8")
    return DatasetInfo(
        name=name,
        version=f"kaavali {version('kaavali')}",
        sha256=hashlib.sha256(blob).hexdigest(),
        item_count=len(tasks),
    )


def frontier_prices(settings: Settings, deployment: str) -> PriceTable | None:
    """The frontier price table, only when a source and a date for the prices are set."""
    if not (settings.frontier_price_source and settings.frontier_price_date):
        return None
    price = Price(
        input_per_mtok=settings.frontier_usd_per_m_prompt,
        output_per_mtok=settings.frontier_usd_per_m_completion,
    )
    return PriceTable(
        source=settings.frontier_price_source,
        date=settings.frontier_price_date,
        prices={deployment: price},
    )


@contextmanager
def open_run(
    settings: Settings,
    ledger: CallBudget,
    *,
    experiment: str,
    run_id: str,
    config: BaseModel | dict[str, Any],
    models: dict[str, ModelRef],
    seed: int | None = None,
    dataset: DatasetInfo | None = None,
    prices: PriceTable | None = None,
    budget_note: str | None = None,
    command: Sequence[str] | None = None,
) -> Iterator[Recorder]:
    """A runlog run in `<runs_dir>/<experiment>/<run_id>/` whose budget is Kaavali's ledger."""
    before = ledger.load().calls_used
    read_after: Callable[[], int | None] = lambda: ledger.load().calls_used  # noqa: E731
    with start_run(
        root=settings.runs_dir,
        project=PROJECT,
        experiment=experiment,
        run_id=run_id,
        config=config,
        command=command,
        seed=seed,
        dataset=dataset,
        models=models,
        prices=prices,
        budget=Budget(
            hard_limit=settings.hard_limit,
            ledger_path=str(settings.ledger_path),
            ledger_before=before,
            note=budget_note,
        ),
        ledger_after=read_after,
        secrets=known_values(settings.azure_env_file),
    ) as run:
        recorder = Recorder(run, ledger, prices)
        if prices is None:
            run.note_null("prices", "no price table set for this run: costs are unpriced")
        run.note_null(
            "calls[*].request_id",
            "null for fake calls and when the provider sends no x-request-id / apim-request-id",
        )
        yield recorder
