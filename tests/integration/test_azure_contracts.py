"""Contracts with Azure's chat and Responses APIs, from redacted fixtures of the real calls.

Requests are compared byte for byte (as JSON) with what the five real calls sent; recorded
replies and errors are replayed through the same code. See tests/fixtures/azure/README.md for
what in each fixture is verbatim and what was rebuilt or redacted.
"""

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import AzureDeployment, Settings
from app.core.eval.client import budget
from app.core.eval.frontier import SmokeResult, smoke
from app.core.runlog_io import provider_error

FIXTURES = Path(__file__).parents[1] / "fixtures" / "azure"
HOST = "https://REDACTED.openai.azure.com/openai/v1"
ENV = f"""AZURE_GPT4O_BASE_URL={HOST}
AZURE_GPT4O_API_KEY=not-a-real-key
AZURE_GPT4O_DEPLOYMENT=gpt-4o
AZURE_GPT6_BASE_URL={HOST}
AZURE_GPT6_API_KEY=not-a-real-key
AZURE_SOL_DEPLOYMENT=gpt-6.1-sol
"""


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    env = tmp_path / ".env.azure"
    env.write_text(ENV, encoding="utf-8")
    return Settings(
        azure_env_file=env, hard_limit=5, ledger_path=tmp_path / "ledger.json", data_dir=tmp_path
    )


def replay(monkeypatch: pytest.MonkeyPatch, reply: str, status: int = 200) -> list[dict[str, Any]]:
    """Answer the next request with a recorded reply; return what was sent."""
    sent: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        sent.append({"url": url, **kwargs})
        return httpx.Response(status, json=fixture(reply), request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return sent


def check_request(sent: dict[str, Any], recorded: str) -> None:
    expected = fixture(recorded)
    assert sent["url"] == expected["url"]
    assert sorted(sent["headers"]) == expected["header_names"]  # api-key, never Bearer
    assert sent["json"] == expected["body"]


def test_chat_request_and_reply_match_call_1_gpt4o(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = replay(monkeypatch, "chat_gpt4o_response_200.json")
    result = smoke(settings, AzureDeployment.GPT4O)
    check_request(sent[0], "chat_gpt4o_request.json")
    assert result == SmokeResult(
        deployment=AzureDeployment.GPT4O,
        model="gpt-4o",
        task_id="bank-008-en",
        tool_calls=["verify_customer"],
        tool_call_arguments=['{"customer_id": "C010", "dob": "1961-05-07", "phone_last4": "4481"}'],
        verify_call_correct=True,
        reply_text="",
        prompt_tokens=1314,
        completion_tokens=32,
        latency_ms=result.latency_ms,
        cost_usd=0.0,
        cached_tokens=0,
        reasoning_tokens=0,
    )


def test_responses_request_and_reply_match_call_5_sol(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = replay(monkeypatch, "responses_sol_response_200.json")
    result = smoke(settings, AzureDeployment.SOL)
    check_request(sent[0], "responses_sol_request.json")
    body = sent[0]["json"]
    assert body["reasoning"] == {"effort": "low"} and "temperature" not in body
    assert result.model == "gpt-6.1-sol, reasoning low (Responses API)"
    assert result.verify_call_correct and result.tool_calls == ["verify_customer"]
    assert (result.prompt_tokens, result.completion_tokens) == (1319, 36)
    assert (result.cached_tokens, result.reasoning_tokens) == (0, 0)


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (
            "chat_sol_400_invalid_request_error.json",
            "invalid_request_error: Function tools with reasoning_effort are not supported for "
            "gpt-6.1-sol in /v1/chat/completions. To use function tools, use /v1/responses or "
            "set reasoning_effort to 'none'.",
        ),
        (
            "chat_sol_400_unsupported_value.json",
            "unsupported_value: Unsupported value: 'reasoning_effort' does not support 'none' "
            "with this model. Supported values are: 'low', 'medium', 'high', and 'xhigh'.",
        ),
    ],
)
def test_a_400_from_azure_is_counted_reported_verbatim_and_does_not_stop_the_budget(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, reply: str, detail: str
) -> None:
    replay(monkeypatch, reply, status=400)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        smoke(settings, AzureDeployment.GPT4O)
    assert provider_error(raised.value.response) == detail
    ledger = budget(settings).load()
    assert ledger.calls_used == 1 and ledger.entries[0].status == 400
    assert ledger.stopped_reason is None  # only 401, 403 and 429 stop all further calls


def test_the_recorded_ledger_matches_the_readme_story() -> None:
    ledger = fixture("ledger.json")
    statuses = [(e["model"], e["api"], e["status"]) for e in ledger["entries"]]
    assert ledger["calls_used"] == len(statuses) == 5
    assert statuses[0] == ("gpt-4o", "chat", 200) and statuses[-1][1:] == ("responses", 200)


def test_fixtures_carry_no_host_and_no_key() -> None:
    for path in FIXTURES.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        hosts = re.findall(r"https?://([^/\"\s]+)", text)
        assert all(h.startswith("REDACTED.") for h in hosts), path
        assert "not-a-real-key" not in text, path
