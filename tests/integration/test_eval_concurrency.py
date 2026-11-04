"""The evaluation 8 episodes at a time gives what one at a time gives, record for record.

ART's server evaluates a trained model 8 episodes at a time (art_eval.EVAL_CONCURRENCY). This
runs the real path: Kaavali's agent, through the budgeted and logged client, into a runlog run.
The model is a fake whose reply depends only on the conversation so far, and whose delays
scramble the order the episodes finish in. Nothing may differ from one at a time except timing.
"""

import hashlib
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from runlog import ModelRef
from runlog.core.validate import validate_run

from app.config import Settings
from app.core.env.kaavali import BudgetExceededError, Endpoint, OpenAICompatAgent
from app.core.env.split import EvalPlan, eval_tasks
from app.core.eval.client import budget, chat_client
from app.core.eval.metrics import evaluate
from app.core.grpo.toy import ToyAgent, new_policy
from app.core.runlog_io import CURRENT_ITEM, open_run
from app.schemas.episode import Episode

FIXTURE = Path(__file__).parents[1] / "fixtures" / "azure" / "chat_gpt4o_response_200.json"
TIMING = {"agent_latency_ms"}  # the only field allowed to differ


def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chat endpoint whose reply text is a digest of the conversation it was sent."""
    template = json.loads(FIXTURE.read_text())

    def post(url: str, **kwargs: Any) -> httpx.Response:
        digest = hashlib.sha256(json.dumps(kwargs["json"]["messages"]).encode()).hexdigest()
        time.sleep(int(digest[:2], 16) / 255 * 0.02)  # 0-20 ms: finish order scrambled
        body = {**template, "choices": [{**template["choices"][0], "finish_reason": "stop"}]}
        body["choices"][0]["message"] = {"role": "assistant", "content": f"noted {digest[:12]}"}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)


def run_eval(tmp_path: Path, name: str, concurrency: int) -> tuple[list[Episode], Path, int]:
    settings = Settings(
        hard_limit=10_000,
        ledger_path=tmp_path / f"{name}-ledger.json",
        runs_dir=tmp_path / "runs",
        azure_env_file=tmp_path / "missing.env",
    )
    endpoint = Endpoint(base_url="http://127.0.0.1:9/v1", model="bank-verifiable")
    models = {"agent": ModelRef(provider="art-vllm", deployment="bank-verifiable")}
    ledger = budget(settings)
    with open_run(
        settings, ledger, experiment="eval", run_id=name, config={}, models=models
    ) as recorder:
        agent = OpenAICompatAgent(chat_client(endpoint, settings, recorder, "art-vllm"), "fake")
        episodes, _ = evaluate(
            eval_tasks(EvalPlan.SMALL)[:6],
            lambda t, k: agent,
            trials=2,
            recorder=recorder,
            arm="fake",
            concurrency=concurrency,
        )
    return episodes, settings.runs_dir / "eval" / name, ledger.load().calls_used


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_eight_at_a_time_matches_one_at_a_time_record_for_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model(monkeypatch)
    one, one_dir, one_calls = run_eval(tmp_path, "one", concurrency=1)
    eight, eight_dir, eight_calls = run_eval(tmp_path, "eight", concurrency=8)

    assert [e.model_dump(exclude=TIMING) for e in eight] == [
        e.model_dump(exclude=TIMING) for e in one
    ]
    items = [(r["item_id"], r["metrics"]) for r in jsonl(one_dir / "items.jsonl")]
    assert [(r["item_id"], r["metrics"]) for r in jsonl(eight_dir / "items.jsonl")] == items
    for run_dir, used in ((one_dir, one_calls), (eight_dir, eight_calls)):
        calls = jsonl(run_dir / "calls.jsonl")
        assert validate_run(run_dir).ok
        assert len(calls) == used  # the ledger lost no call
        assert sorted(c["ledger_seq"] for c in calls) == list(range(1, used + 1))
        assert None not in {c["item_id"] for c in calls}
    one_items = [c["item_id"] for c in jsonl(one_dir / "calls.jsonl")]
    eight_items = [c["item_id"] for c in jsonl(eight_dir / "calls.jsonl")]
    assert Counter(eight_items) == Counter(one_items)  # every call tagged with its own episode
    assert eight_items != one_items  # the episodes really did run at once


def test_a_seeded_fake_policy_gives_the_same_episodes_in_any_order() -> None:
    """The toy policy samples from a generator seeded per (task, trial), and the scripted
    customer and actions are seeded by the trial: the order the episodes run in cannot matter."""
    tasks = eval_tasks(EvalPlan.SMALL)[:10]

    def make_agent(task: Any, trial: int) -> ToyAgent:
        time.sleep(random.random() * 0.005)  # scramble the start order too
        return ToyAgent(new_policy(), random.Random(f"{task.id}:{trial}"), trial=trial)

    one, _ = evaluate(tasks, make_agent, trials=3, concurrency=1)
    eight, _ = evaluate(tasks, make_agent, trials=3, concurrency=8)
    assert [e.model_dump(exclude=TIMING) for e in eight] == [
        e.model_dump(exclude=TIMING) for e in one
    ]


def test_each_episode_thread_sees_its_own_item() -> None:
    seen: list[tuple[Any, tuple[str, str] | None]] = []
    lock = threading.Lock()

    def make_agent(task: Any, trial: int) -> ToyAgent:
        with lock:
            seen.append(((f"{task.id}/t{trial}", "arm"), CURRENT_ITEM.get()))
        return ToyAgent(new_policy(), random.Random(0), trial=trial)

    evaluate(eval_tasks(EvalPlan.SMALL)[:8], make_agent, trials=2, arm="arm", concurrency=8)
    assert len(seen) == 16 and all(expected == got for expected, got in seen)


def test_the_shared_ledger_stops_exactly_at_the_hard_limit_from_eight_threads(
    tmp_path: Path,
) -> None:
    """Kaavali's budget rewrites its ledger file on every call; without the lock, threads could
    both pass the limit check or lose each other's calls."""
    settings = Settings(hard_limit=150, ledger_path=tmp_path / "ledger.json")
    ledger = budget(settings)

    def spend(n: int) -> int:
        taken = 0
        for _ in range(n):
            try:
                index = ledger.reserve("agent", "m")
            except BudgetExceededError:
                continue
            ledger.record_status(index, 200)
            taken += 1
        return taken

    with ThreadPoolExecutor(8) as pool:
        taken = sum(pool.map(spend, [25] * 8))

    saved = ledger.load()
    assert taken == saved.calls_used == len(saved.entries) == 150
    assert {entry.status for entry in saved.entries} == {200}


def test_concurrency_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        evaluate([], lambda t, k: None, trials=1, concurrency=0)  # type: ignore[arg-type,return-value]
