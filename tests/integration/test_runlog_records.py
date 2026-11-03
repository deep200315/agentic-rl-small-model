"""Every model call through Kaavali's client is one runlog record, matched to the ledger."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from runlog import ModelRef
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.env.kaavali import (
    BudgetExceededError,
    CallBudget,
    Endpoint,
    Message,
    ProviderStoppedError,
    Role,
)
from app.core.runlog_io import LoggedChatClient, episode_item, open_run

KEY = "fake-secret-key-for-redaction-check"
FIXTURES = Path(__file__).parents[1] / "fixtures" / "azure"
ASK = [Message(role=Role.USER, content="My card ending 1234 is lost.")]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        hard_limit=3,
        ledger_path=tmp_path / "ledger.json",
        runs_dir=tmp_path / "runs",
        azure_env_file=tmp_path / "missing.env",
    )


def reply_with(monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any]) -> None:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        headers = {"x-request-id": "8f14e45f-ceea-467a-9575-9f0d7c1b2e3a"}
        return httpx.Response(
            status, json=body, headers=headers, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)


def endpoint() -> Endpoint:
    return Endpoint(
        base_url="https://acme-1.openai.azure.com/openai/v1",
        model="gpt-4o",
        api_key=KEY,
        auth="api-key",
    )


def calls_of(run_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "calls.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def run_calls(settings: Settings, n: int) -> Path:
    ledger = CallBudget(settings.hard_limit, settings.ledger_path)
    models = {"agent": ModelRef(provider="azure", deployment="gpt-4o")}
    with open_run(
        settings, ledger, experiment="t", run_id="r1", config={"n": n}, models=models
    ) as recorder:
        client = LoggedChatClient(endpoint(), ledger, recorder, provider="azure")
        for i in range(n):
            with episode_item(f"item-{i}", "gpt-4o"):
                client.chat(ASK, purpose="agent")
    return settings.runs_dir / "t" / "r1"


def test_each_call_is_a_real_record_with_its_ledger_seq_and_tokens(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply_with(
        monkeypatch, 200, json.loads((FIXTURES / "chat_gpt4o_response_200.json").read_text())
    )
    run_dir = run_calls(settings, 2)
    calls = calls_of(run_dir)
    assert [(c["ledger_seq"], c["real"], c["http_status"]) for c in calls] == [
        (1, True, 200),
        (2, True, 200),
    ]
    assert [c["item_id"] for c in calls] == ["item-0", "item-1"]
    assert {c["request_id"] for c in calls} == {"8f14e45f-ceea-467a-9575-9f0d7c1b2e3a"}
    assert calls[0]["tokens"] == {"input": 1314, "cached_input": 0, "output": 32, "reasoning": 0}
    assert calls[0]["cost_usd"] is None and calls[0]["cost_null_reason"] == "unpriced"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert (manifest["budget"]["ledger_before"], manifest["budget"]["ledger_after"]) == (0, 2)
    report = validate_run(run_dir, secrets=[KEY])
    assert report.ok, report.errors


def test_a_400_is_recorded_with_azures_text_and_the_run_still_validates(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = json.loads((FIXTURES / "chat_sol_400_unsupported_value.json").read_text())
    reply_with(monkeypatch, 400, body)
    with pytest.raises(httpx.HTTPStatusError):
        run_calls(settings, 1)
    run_dir = settings.runs_dir / "t" / "r1"
    [call] = calls_of(run_dir)
    assert call["http_status"] == 400 and call["ledger_seq"] == 1
    assert call["error_type"] == "HTTPStatusError"
    assert call["error_message"].startswith("unsupported_value: Unsupported value")
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "failed"
    report = validate_run(run_dir, secrets=[KEY])
    assert report.ok, report.errors


def test_a_401_stop_is_recorded_with_the_status_from_the_ledger(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply_with(monkeypatch, 401, {"error": {"code": "401", "message": "Access denied"}})
    with pytest.raises(ProviderStoppedError):
        run_calls(settings, 1)
    [call] = calls_of(settings.runs_dir / "t" / "r1")
    assert (call["http_status"], call["error_type"], call["ledger_seq"]) == (
        401,
        "ProviderStoppedError",
        1,
    )
    assert validate_run(settings.runs_dir / "t" / "r1", secrets=[KEY]).ok


def test_a_call_the_budget_refuses_is_not_a_model_call(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply_with(monkeypatch, 200, {})
    refused = settings.model_copy(update={"hard_limit": 0})
    with pytest.raises(BudgetExceededError):
        run_calls(refused, 1)
    run_dir = refused.runs_dir / "t" / "r1"
    assert calls_of(run_dir) == []
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert (manifest["budget"]["ledger_before"], manifest["budget"]["ledger_after"]) == (0, 0)
    assert validate_run(run_dir, secrets=[KEY]).ok


def test_no_record_holds_the_key_or_the_resource_host(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply_with(
        monkeypatch, 200, json.loads((FIXTURES / "chat_gpt4o_response_200.json").read_text())
    )
    run_dir = run_calls(settings, 1)
    for path in run_dir.rglob("*"):
        if path.is_file():
            text = path.read_text()
            assert KEY not in text and "acme-1.openai.azure.com" not in text, path
