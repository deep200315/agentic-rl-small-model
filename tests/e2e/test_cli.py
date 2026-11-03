import json
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from runlog.core.validate import validate_tree
from typer.testing import CliRunner, Result

from app.cli import app
from app.config import get_settings
from app.core.pipeline import POLICY_FILE
from app.core.run_files import read_run
from app.schemas.reward import RewardKind
from app.schemas.run import EvalRole
from app.schemas.sft import SFTRecord

FRONTIER_ENDPOINT = {
    "ARL_FRONTIER_BASE_URL": "http://frontier.test/v1",
    "ARL_FRONTIER_MODEL": "frontier-model",
}
FRONTIER_PRICES = {
    "ARL_FRONTIER_USD_PER_M_PROMPT": "1.0",
    "ARL_FRONTIER_USD_PER_M_COMPLETION": "4.0",
    "ARL_FRONTIER_PRICE_SOURCE": "provider price page",
}


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Every ARL_ setting points into tmp_path; the working directory has no .env."""
    for key in [k for k in os.environ if k.startswith("ARL_")]:
        monkeypatch.delenv(key)
    data = tmp_path / "data"
    monkeypatch.setenv("ARL_DATA_DIR", str(data))
    monkeypatch.setenv("ARL_DATABASE_URL", f"sqlite:///{tmp_path / 'arl.db'}")
    monkeypatch.setenv("ARL_LEDGER_PATH", str(tmp_path / "ledger.json"))
    monkeypatch.setenv("ARL_HARD_LIMIT", "0")
    monkeypatch.setenv("ARL_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield data
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def http_posts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every real model call ends in httpx.post inside Kaavali's client: record, never send."""
    sent: list[str] = []
    monkeypatch.setattr(httpx, "post", lambda url, **_: sent.append(url))
    return sent


def arl(*args: str) -> Result:
    return CliRunner().invoke(app, list(args))


def arl_ok(*args: str) -> str:
    result = arl(*args)
    assert result.exit_code == 0, result.output
    return result.output


def test_sft_data_writes_chat_records(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "sft.jsonl"
    output = arl_ok("sft-data", "--out", str(out))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert output.strip() == f"wrote {len(lines)} records to {out}"
    assert len(lines) == 72  # 9 intents x 4 languages x 2 per cell
    assert SFTRecord.model_validate_json(lines[0]).messages[0].role == "system"


def test_train_toy_with_judge_reward_writes_and_imports_a_run(data_dir: Path) -> None:
    output = arl_ok("train-toy", "--reward", "judge", "--steps", "3")
    [folder] = (data_dir / "runs").glob("toy-judge-*")
    run = read_run(folder)
    assert run.summary.reward_kind is RewardKind.JUDGE
    assert [p.step for p in run.curve] == [0, 1, 2]
    assert (folder / POLICY_FILE).exists()
    assert f"imported {run.summary.id} (toy_grpo, fake)" in output


def test_eval_toy_scores_the_latest_verifiable_toy_run(data_dir: Path) -> None:
    arl_ok("train-toy", "--steps", "3")
    output = arl_ok("eval", "--agent", "toy", "--trials", "2", "--limit", "8")
    [toy] = (data_dir / "runs").glob("toy-verifiable-*")
    [folder] = (data_dir / "runs").glob("eval-toy-*")
    result = read_run(folder).eval
    assert result is not None
    assert (result.tasks, result.trials, result.episodes) == (8, 2, 16)
    assert set(result.pass_k) == {1, 2}
    assert result.role is EvalRole.POLICY and toy.name in result.model
    assert f"run folder: {folder}" in output


def test_eval_toy_without_a_toy_run_says_to_train_first(data_dir: Path) -> None:
    result = arl("eval", "--agent", "toy", "--trials", "1", "--limit", "1")
    assert result.exit_code == 1
    assert "arl train-toy" in result.output


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "or ARL_FRONTIER_BASE_URL and ARL_FRONTIER_MODEL first"),
        (FRONTIER_PRICES, "or ARL_FRONTIER_BASE_URL and ARL_FRONTIER_MODEL first"),
        (FRONTIER_ENDPOINT, "stopped: the call budget is used up"),  # unpriced, but runs
    ],
    ids=["nothing-set", "prices-only", "endpoint-only"],
)
def test_eval_frontier_without_settings_fails_with_the_missing_names(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, str], message: str
) -> None:
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    result = arl("eval", "--agent", "frontier", "--trials", "1", "--limit", "1")
    assert result.exit_code == 1
    assert message in result.output


def test_eval_frontier_at_hard_limit_zero_stops_before_any_http_call(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, http_posts: list[str]
) -> None:
    for key, value in (FRONTIER_ENDPOINT | FRONTIER_PRICES).items():
        monkeypatch.setenv(key, value)
    result = arl("eval", "--agent", "frontier", "--trials", "1", "--limit", "1")
    assert result.exit_code == 1
    assert "stopped: the call budget is used up" in result.output
    assert "real calls used: 0 of ARL_HARD_LIMIT=0" in result.output
    assert "KAAVALI_" not in result.output
    assert http_posts == []
    assert not (data_dir / "runs").exists()


def test_budget_reports_no_real_calls_used(data_dir: Path) -> None:
    assert arl_ok("budget") == "real calls used: 0 / ARL_HARD_LIMIT=0\n"


def test_demo_imports_five_runs_and_runs_lists_them(data_dir: Path) -> None:
    imported = [line for line in arl_ok("demo", "--steps", "3").splitlines() if line]
    assert len(imported) == 5 and all(line.startswith("imported ") for line in imported)
    assert (data_dir / "sft" / "train.jsonl").exists()

    listed = arl_ok("runs").splitlines()
    assert {line.split()[0] for line in listed} == {line.split()[1] for line in imported}
    assert Counter(line.split()[1] for line in listed) == {"toy_grpo": 3, "eval": 2}


def test_demo_leaves_a_valid_runlog_run_for_every_experiment(data_dir: Path) -> None:
    arl_ok("demo", "--steps", "2")
    root = Path(os.environ["ARL_RUNS_DIR"])
    reports = validate_tree(root)
    assert reports and all(r.ok for r in reports.values()), {
        str(p): r.errors for p, r in reports.items() if not r.ok
    }
    by_experiment = Counter(path.parent.name for path in reports)
    assert by_experiment == {"toy-grpo": 3, "eval": 2}
    for run_dir in reports:
        manifest = json.loads((run_dir / "manifest.json").read_text())
        assert manifest["status"] == "succeeded"
        assert manifest["budget"]["ledger_before"] == manifest["budget"]["ledger_after"] == 0
        calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
        items = (run_dir / "items.jsonl").read_text().splitlines()
        assert calls and not any(c["real"] for c in calls)  # fakes only, all recorded
        if run_dir.parent.name == "toy-grpo":
            assert len(items) == 2 * 8 * 4  # steps x tasks per step x group size
            steps = [
                line
                for line in (run_dir / "run.log").read_text().splitlines()
                if "train_step" in line
            ]
            assert len(steps) == 2
        else:
            assert len(items) == 30 * 4  # the small plan x 4 trials
