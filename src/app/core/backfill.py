"""Backfill of the five real Azure smoke calls (2026-11-03) into runlog runs, no new calls.

The calls ran before runlog existed. What is known about each one is written down below from
the sources of the time: the ledger (`.arl/llm_ledger.json`: when each call was reserved and its
HTTP status), the smoke results saved by `arl frontier smoke` (tokens, latency, the tool call),
the errors it printed, and git (the commit of this project and of Kaavali at each call). Fields
that were never recorded are null, each with its reason in the manifest's `nulls`. Each call is
its own run of the `frontier-smoke` experiment, as it was its own `arl frontier smoke` command.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from runlog import (
    SCHEMA_VERSION,
    Api,
    Budget,
    CallRecord,
    GitInfo,
    ItemRecord,
    ModelRef,
    Status,
    Tokens,
    ToolCall,
    collect_environment,
    summarize,
)
from runlog.core.writer import config_sha256
from runlog.schemas import ErrorInfo, LogLine, Manifest, NullReason

from app.core.eval.frontier import smoke_conversation
from app.core.runlog_io import PROJECT, dataset_info

EXPERIMENT = "frontier-smoke"
LEDGER_PATH = ".arl/llm_ledger.json"
UNPRICED = "unpriced"


@dataclass(frozen=True)
class SmokeCall:
    seq: int  # position on the ledger
    at: str  # when the ledger reserved the call (ISO, UTC)
    deployment: str  # the `arl frontier smoke` argument
    model: str  # the Azure deployment name sent
    arm: str  # how the results labelled the model at the time
    api: Api
    request: "Request"  # the request settings in force
    commit: str  # this project's commit when the call ran
    kaavali_commit: str
    status: int
    tokens: Tokens | None = None  # None: the call failed, nothing came back
    latency_ms: float | None = None
    error: str | None = None  # Azure's error code and message, as printed then


VERIFY = '{"customer_id": "C010", "dob": "1961-05-07", "phone_last4": "4481"}'
Request = dict[str, str | int | float | bool | None]
SOL_CHAT: Request = {"auth": "api-key", "reasoning": True, "max_completion_tokens": 2048}

CALLS = (
    SmokeCall(
        seq=1,
        at="2026-11-03T11:15:17.815763Z",
        deployment="gpt4o",
        model="gpt-4o",
        arm="gpt-4o",
        api=Api.CHAT,
        request={"auth": "api-key", "max_tokens": 512, "temperature": 0.0},
        commit="40522fd",
        kaavali_commit="c60ae3a",
        status=200,
        tokens=Tokens(input=1314, output=32),
        latency_ms=2039.934,
    ),
    SmokeCall(
        seq=2,
        at="2026-11-03T11:15:26.515155Z",
        deployment="sol",
        model="gpt-6.1-sol",
        arm="gpt-6.1-sol",
        api=Api.CHAT,
        request=SOL_CHAT,
        commit="40522fd",
        kaavali_commit="c60ae3a",
        status=400,
    ),
    SmokeCall(
        seq=3,
        at="2026-11-03T11:17:09.819510Z",
        deployment="sol",
        model="gpt-6.1-sol",
        arm="gpt-6.1-sol",
        api=Api.CHAT,
        request=SOL_CHAT,
        commit="47bd180",
        kaavali_commit="c60ae3a",
        status=400,
        error="invalid_request_error: Function tools with reasoning_effort are not supported for "
        "gpt-6.1-sol in /v1/chat/completions. To use function tools, use /v1/responses or set "
        "reasoning_effort to 'none'.",
    ),
    SmokeCall(
        seq=4,
        at="2026-11-03T11:20:43.588888Z",
        deployment="sol",
        model="gpt-6.1-sol",
        arm="gpt-6.1-sol (reasoning off)",
        api=Api.CHAT,
        request={
            "auth": "api-key",
            "reasoning": True,
            "reasoning_effort": "none",
            "max_completion_tokens": 512,
        },
        commit="963a6ef",
        kaavali_commit="1c29be5",
        status=400,
        error="unsupported_value: Unsupported value: 'reasoning_effort' does not support 'none' "
        "with this model. Supported values are: 'low', 'medium', 'high', and 'xhigh'.",
    ),
    SmokeCall(
        seq=5,
        at="2026-11-03T11:33:13.803226Z",
        deployment="sol",
        model="gpt-6.1-sol",
        arm="gpt-6.1-sol, reasoning low (Responses API)",
        api=Api.RESPONSES,
        request={
            "auth": "api-key",
            "reasoning": True,
            "reasoning_effort": "low",
            "max_output_tokens": 4096,
        },
        commit="c0bb309",
        kaavali_commit="064e24b",
        status=200,
        tokens=Tokens(input=1319, output=36),
        latency_ms=3620.699,
    ),
)


def check_ledger(path: Path) -> None:
    """Refuse to backfill if the ledger disagrees with the table (when the ledger is here)."""
    if not path.is_file():
        return
    ledger = json.loads(path.read_text(encoding="utf-8"))
    entries = [(e["at"].replace("+00:00", "Z"), e["model"], e["status"]) for e in ledger["entries"]]
    expected = [(c.at, c.model, c.status) for c in CALLS]
    if entries[: len(CALLS)] != expected:
        raise ValueError(f"{path} does not match the five recorded smoke calls")


def _nulls(call: SmokeCall) -> list[NullReason]:
    nulls = [
        NullReason(field="ended_at", reason="not recorded: the ledger keeps when a call started"),
        NullReason(field="calls[*].request_id", reason="response headers were not kept"),
        NullReason(field="prices", reason="no prices were set for the smoke calls"),
        NullReason(
            field="environment",
            reason="collected at backfill time on the same Mac the calls ran on",
        ),
    ]
    if call.tokens is not None and call.seq == 1:
        nulls.append(
            NullReason(
                field="calls[*].tokens.cached_input,reasoning",
                reason="0: Kaavali's client did not read them then (added in Kaavali 39326c8)",
            )
        )
    if call.latency_ms is None:
        nulls.append(NullReason(field="calls[*].latency_ms", reason="not kept for failed calls"))
    if call.status != 200 and call.error is None:
        nulls.append(
            NullReason(
                field="calls[*].error_message",
                reason="Azure's error body was not kept for this call (fixed in 47bd180)",
            )
        )
    return nulls


def write_backfill(runs_dir: Path) -> list[Path]:
    """One run per smoke call under `<runs_dir>/frontier-smoke/`; returns the run folders."""
    task, _ = smoke_conversation()
    environment = collect_environment()
    folders = []
    for call in CALLS:
        at = datetime.fromisoformat(call.at.replace("Z", "+00:00"))
        run_id = f"{at:%Y%m%dT%H%M%SZ}-frontier-smoke-call{call.seq}-{call.deployment}"
        ok = call.status == 200
        config = {
            "deployment": call.deployment,
            "model": call.model,
            "api": call.api.value,
            **call.request,
            "kaavali_commit": call.kaavali_commit,
        }
        record = CallRecord(
            schema_version=SCHEMA_VERSION,
            call_id="c000001",
            item_id=task.id,
            arm=call.arm,
            role="agent",
            provider="azure",
            deployment=call.model,
            api=call.api,
            real=True,
            started_at=at,
            latency_ms=call.latency_ms,
            http_status=call.status,
            error_type=None if ok else "HTTPStatusError",
            error_message=call.error,
            tokens=call.tokens or Tokens(),
            cost_usd=None,
            cost_null_reason=UNPRICED,
            ledger_seq=call.seq,
        )
        item = ItemRecord(
            schema_version=SCHEMA_VERSION,
            item_id=task.id,
            arm=call.arm,
            input=task.opening,
            reference=json.dumps(task.expected_actions[0].model_dump(mode="json")),
            output="" if ok else None,
            tool_calls=[ToolCall(name="verify_customer", arguments=VERIFY)] if ok else [],
            metrics={"verify_call_correct": ok},
            n_calls=1,
            tokens=call.tokens or Tokens(),
            latency_ms=call.latency_ms,
            error=None if ok else f"HTTP {call.status} {call.error or '(error body not kept)'}",
        )
        manifest = Manifest(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            project=PROJECT,
            experiment=EXPERIMENT,
            command=["arl", "frontier", "smoke", call.deployment],
            started_at=at,
            status=Status.SUCCEEDED if ok else Status.FAILED,
            git=GitInfo(commit=call.commit, dirty=False),
            config=config,
            config_sha256=config_sha256(config),
            dataset=dataset_info([task], "kaavali-smoke-conversation"),
            models={"agent": ModelRef(provider="azure", deployment=call.model)},
            budget=Budget(
                hard_limit=call.seq,
                ledger_path=LEDGER_PATH,
                ledger_before=call.seq - 1,
                ledger_after=call.seq,
            ),
            environment=environment,
            error=None if ok else ErrorInfo(type="HTTPStatusError", message=f"HTTP {call.status}"),
            backfilled=True,
            nulls=_nulls(call),
        )
        summary = summarize(run_id=run_id, experiment=EXPERIMENT, items=[item], calls=[record])
        log = LogLine(
            schema_version=SCHEMA_VERSION,
            ts=at,
            level="info",
            event="backfilled",
            run_id=run_id,
            fields={"source": "ledger, smoke results and printed errors of 2026-11-03"},
        )
        folder = runs_dir / EXPERIMENT / run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
        (folder / "calls.jsonl").write_text(record.model_dump_json() + "\n")
        (folder / "items.jsonl").write_text(item.model_dump_json() + "\n")
        (folder / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n")
        (folder / "run.log").write_text(log.model_dump_json() + "\n")
        folders.append(folder)
    return folders
