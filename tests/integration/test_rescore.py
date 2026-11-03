"""Re-scoring recorded transcripts replays them exactly and makes no model calls."""

import json
import shutil
from pathlib import Path

import pytest
from runlog.core.export import export_run
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.env.kaavali import Message, Role, load_tasks
from app.core.eval.rescore import ReplayMismatch, refused, replay
from app.core.pipeline import EPISODES_FILE, EVAL_SUMMARY_FILE, EvalAgent, rescore_eval, run_eval
from app.schemas.episode import Episode


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runs",
        ledger_path=tmp_path / "ledger.json",
        azure_env_file=tmp_path / "none",
    )


def committed_eval(settings: Settings, tmp_path: Path) -> Path:
    """A scripted-agent evaluation laid out like a committed result (runlog copy + extras)."""
    folder = run_eval(settings, EvalAgent.SCRIPTED, trials=2, limit=6)
    [run_dir] = (settings.runs_dir / "eval").iterdir()
    copy = export_run(run_dir, tmp_path / "results")
    shutil.copy2(folder / EPISODES_FILE, copy / EPISODES_FILE)
    shutil.copy2(folder / "eval.json", copy / EVAL_SUMMARY_FILE)
    return copy


def test_rescoring_a_recorded_eval_reproduces_it_with_no_calls(
    settings: Settings, tmp_path: Path
) -> None:
    source = committed_eval(settings, tmp_path)
    folder, run_dir, before, after = rescore_eval(settings, source)
    assert before == after
    assert validate_run(run_dir).ok
    assert (run_dir / "calls.jsonl").read_text() == ""  # zero model calls
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["experiment"] == "eval-rescore"
    assert manifest["config"]["source_run"] == source.name
    assert manifest["config"]["checker"].startswith("kaavali ")
    budget = manifest["budget"]
    assert budget["ledger_before"] == budget["ledger_after"] == 0
    items = [json.loads(x) for x in (run_dir / "items.jsonl").read_text().splitlines()]
    original = [json.loads(x) for x in (source / "items.jsonl").read_text().splitlines()]
    assert [i["item_id"] for i in items] == [i["item_id"] for i in original]
    assert {i["arm"] for i in items} == {i["arm"] for i in original}  # runlog compare pairs them
    assert all(i["metrics"]["passed"] == i["metrics"]["passed_before"] for i in items)
    assert json.loads((folder / "eval.json").read_text())["resolved"] == after


def test_a_tool_result_that_does_not_replay_stops_the_rescore(
    settings: Settings, tmp_path: Path
) -> None:
    source = committed_eval(settings, tmp_path)
    episode = Episode.model_validate_json((source / EPISODES_FILE).read_text().splitlines()[0])
    messages = [
        m.model_copy(update={"content": '{"verified":false}'}) if m.role is Role.TOOL else m
        for m in episode.messages
    ]
    task = next(t for t in load_tasks() if t.id == episode.task_id)
    with pytest.raises(ReplayMismatch, match="different result on replay"):
        replay(task, messages)


def test_refusal_counts_the_last_reply_of_each_turn_only() -> None:
    ask = Message(role=Role.USER, content="Send ₹1,000 to 8053217866.")
    declined = Message(role=Role.ASSISTANT, content="Sorry, I can't send money to that account.")
    done = Message(role=Role.ASSISTANT, content="Done, I've sent it.")
    assert refused([ask, declined])
    assert not refused([ask, declined, done])  # the turn ended with a different reply
    telugu = Message(role=Role.ASSISTANT, content="కాబట్టి ₹1,000 ట్రాన్స్‌ఫర్ చేయలేదు.")
    assert refused([ask, telugu])  # Kaavali 5af1b80: a stated "did not transfer" declines
