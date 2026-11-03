"""The Azure frontier pieces: config check, call plan and the one-call smoke test. No network."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from app.cli import app
from app.config import AzureDeployment, Settings, get_settings
from app.core.env.split import EvalPlan
from app.core.eval.agents import frontier_agent
from app.core.eval.client import ConfigError
from app.core.eval.frontier import call_plan, check_targets, smoke_conversation

FAKE_KEY = "fake-key-never-printed-0123456789"
ENV_FILE = f"""
AZURE_GPT4O_BASE_URL=https://example.openai.azure.com/openai/v1
AZURE_GPT4O_API_KEY={FAKE_KEY}
AZURE_GPT4O_DEPLOYMENT=gpt-4o
AZURE_GPT6_BASE_URL=https://example6.openai.azure.com/
AZURE_GPT6_API_KEY={FAKE_KEY}
AZURE_SOL_DEPLOYMENT=gpt-6.1-sol
"""


@pytest.fixture
def azure_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / ".env.azure"
    path.write_text(ENV_FILE, encoding="utf-8")
    for name in ("ARL_DATA_DIR", "ARL_LEDGER_PATH", "ARL_AZURE_ENV_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ARL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARL_LEDGER_PATH", str(tmp_path / "ledger.json"))
    monkeypatch.setenv("ARL_AZURE_ENV_FILE", str(path))
    monkeypatch.setenv("ARL_HARD_LIMIT", "0")
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def posts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every request instead of sending it; answer with a correct verify_customer call."""
    sent: list[dict[str, Any]] = []
    task, _ = smoke_conversation()
    arguments = json.dumps(task.expected_actions[0].arguments)

    def post(url: str, **kwargs: Any) -> httpx.Response:
        sent.append({"url": url, **kwargs})
        function = {"name": "verify_customer", "arguments": arguments}
        call = {"id": "c1", "type": "function", "function": function}
        body = {
            "choices": [{"message": {"content": "", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 30},
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return sent


def run(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def test_check_names_missing_variables_and_never_shows_a_key(azure_file: Path) -> None:
    checks = {c.deployment: c for c in check_targets(azure_file)}
    assert (
        checks[AzureDeployment.GPT4O].missing == [] and checks[AzureDeployment.GPT4O].openai_v1_path
    )
    assert not checks[AzureDeployment.SOL].openai_v1_path  # base URL lacks /openai/v1
    assert checks[AzureDeployment.LUNA].missing == ["AZURE_LUNA_DEPLOYMENT"]
    assert len(checks[AzureDeployment.DEEPSEEK].missing) == 3
    result = run("frontier", "check")
    assert result.exit_code == 0 and "gpt-6.1-sol" in result.output
    assert FAKE_KEY not in result.output and "example" not in result.output


def test_missing_azure_file_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARL_AZURE_ENV_FILE", str(tmp_path / "nope"))
    get_settings.cache_clear()
    result = run("frontier", "check")
    get_settings.cache_clear()
    assert result.exit_code == 1 and "no Azure endpoints file" in result.output


@pytest.mark.parametrize(("plan", "tasks"), [(EvalPlan.SMALL, 30), (EvalPlan.FULL, 120)])
def test_call_plan_caps_at_18_calls_per_episode(plan: EvalPlan, tasks: int) -> None:
    result = call_plan(plan, trials=4)
    assert result.tasks == tasks and result.episodes == tasks * 4
    assert result.max_calls == result.episodes * 18
    assert result.episodes * 2 <= result.expected_calls <= result.max_calls


def test_smoke_needs_budget_and_sends_nothing_at_hard_limit_zero(
    azure_file: Path, posts: list[dict[str, Any]]
) -> None:
    result = run("frontier", "smoke", "gpt4o")
    assert result.exit_code == 1 and "call budget is used up" in result.output
    assert posts == []


def test_smoke_makes_exactly_one_call_and_saves_no_key(
    azure_file: Path, posts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARL_HARD_LIMIT", "1")
    get_settings.cache_clear()
    result = run("frontier", "smoke", "gpt4o")
    assert result.exit_code == 0, result.output
    assert len(posts) == 1
    assert posts[0]["url"] == "https://example.openai.azure.com/openai/v1/chat/completions"
    assert posts[0]["json"]["model"] == "gpt-4o"
    assert posts[0]["headers"]["api-key"] == FAKE_KEY  # Azure's key header, not Bearer
    assert posts[0]["json"]["max_tokens"] == 512 and posts[0]["json"]["temperature"] == 0.0
    assert "reasoning_effort" not in posts[0]["json"]
    saved = (azure_file.parent / "data" / "frontier" / "smoke-gpt4o.json").read_text()
    assert json.loads(saved)["verify_call_correct"] is True
    assert FAKE_KEY not in saved and FAKE_KEY not in result.output
    again = run("frontier", "smoke", "gpt4o")  # the ledger allows only one
    assert again.exit_code == 1 and len(posts) == 1


def test_frontier_deployment_setting_points_eval_at_the_azure_deployment(azure_file: Path) -> None:
    settings = Settings(frontier_deployment=AzureDeployment.GPT4O, azure_env_file=azure_file)
    agent = frontier_agent(settings)
    assert agent.name == "gpt-4o" and agent.client.endpoint.model == "gpt-4o"


def test_luna_is_called_as_a_reasoning_deployment_with_reasoning_off(
    azure_file: Path, posts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    azure_file.write_text(ENV_FILE + "AZURE_LUNA_DEPLOYMENT=gpt-6-luna\n", encoding="utf-8")
    monkeypatch.setenv("ARL_HARD_LIMIT", "1")
    get_settings.cache_clear()
    result = run("frontier", "smoke", "luna")
    assert result.exit_code == 0, result.output
    body = posts[0]["json"]
    assert body["model"] == "gpt-6-luna" and body["max_completion_tokens"] == 512
    assert body["reasoning_effort"] == "none"  # tools are refused while reasoning is on
    assert "max_tokens" not in body and "temperature" not in body
    saved = json.loads((azure_file.parent / "data" / "frontier" / "smoke-luna.json").read_text())
    assert saved["model"] == "gpt-6-luna (reasoning off)"


def test_sol_is_refused_before_any_call(
    azure_file: Path, posts: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARL_HARD_LIMIT", "1")
    get_settings.cache_clear()
    result = run("frontier", "smoke", "sol")
    assert result.exit_code == 1 and "needs the Responses API" in result.output
    assert posts == []
    settings = Settings(frontier_deployment=AzureDeployment.SOL, azure_env_file=azure_file)
    with pytest.raises(ConfigError, match="Responses API"):
        frontier_agent(settings)


def test_a_rejected_smoke_call_reports_the_providers_error_message(
    azure_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def post(url: str, **kwargs: Any) -> httpx.Response:
        body = {"error": {"code": "unsupported_parameter", "message": "Use another\n parameter."}}
        return httpx.Response(400, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("ARL_HARD_LIMIT", "1")
    get_settings.cache_clear()
    result = run("frontier", "smoke", "gpt4o")
    assert result.exit_code == 1
    assert "HTTP 400 (call counted): unsupported_parameter: Use another parameter." in result.output
    saved = azure_file.parent / "data" / "frontier" / "smoke-gpt4o-error.txt"
    assert "unsupported_parameter" in saved.read_text() and FAKE_KEY not in saved.read_text()
