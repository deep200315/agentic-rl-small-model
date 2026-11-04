"""`train_grpo` through its whole code path on a CPU, with only ART stubbed.

The eleventh smoke's rollouts ran, then ART refused to train: "Trainable Choice is missing vLLM
prompt_token_ids/token_ids" (art/preprocessing/tokenize.py:705-709). The rollouts had used a
plain OpenAI client, and only ART's own client attaches those ids. The process then waited on
ART's threads until the step's time limit, since nothing closed the backend.

The stand-in `art` behaves as ART 0.5.23 does where it matters here: its client is async and
belongs to the event loop, it attaches the token ids to each Choice (or not, as the eleventh
smoke's plain client did not), and `backend.train` refuses a Choice without them.
"""

import asyncio
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from app.core.env.environment import run_episode
from app.core.env.kaavali import load_tasks
from app.core.rewards.judge import KeywordJudge
from app.core.runlog_io import CURRENT_ITEM
from app.core.train import art_grpo
from app.core.train.art_agent import LoopCompletions
from app.core.train.art_grpo import close_backend, step_batch, train_grpo
from app.core.train.profiles import GPUProfile, grpo_config
from app.core.train.session import SessionClock
from app.schemas.reward import RewardKind

ART_REFUSAL = "Trainable Choice is missing vLLM prompt_token_ids/token_ids."


def fake_art(*, token_ids: bool, train_error: str | None = None) -> dict[str, ModuleType]:
    """`art` and `art.local` as `train_grpo` uses them; `calls` records what happened.

    Like ART, the server's watcher holds a thread of the loop's default pool while the server
    runs (art/utils/lifecycle.py:207-208), and the client needs one from that pool to connect
    (httpx's getaddrinfo)."""
    calls: dict[str, Any] = {"closed": 0, "requests": [], "trained": [], "loops": set()}
    server_stopped = threading.Event()

    class LocalBackend:
        def __init__(self, *, path: str) -> None:
            assert Path(path).is_absolute(), path

        async def train(self, model: Any, groups: list[Any], **kwargs: Any) -> Any:
            if train_error:
                raise RuntimeError(train_error)
            for group in groups:
                for trajectory in group.trajectories:
                    for item in trajectory.messages_and_choices:
                        if isinstance(item, dict):
                            continue
                        extra = item.model_extra or {}
                        if "prompt_token_ids" not in extra or "token_ids" not in extra:
                            raise RuntimeError(ART_REFUSAL)  # tokenize.py:705-709
                        calls["trained"].append(item)
            return SimpleNamespace(metrics={"kl": 0.0}, step=1)

        async def close(self) -> None:
            calls["closed"] += 1
            server_stopped.set()

    class TrainableModel:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def register(self, backend: LocalBackend) -> None:
            loop = asyncio.get_running_loop()
            calls["watcher"] = loop.run_in_executor(None, server_stopped.wait)

        async def get_step(self) -> int:
            return 0

        def get_inference_name(self) -> str:
            return str(self.kwargs["name"])

        async def log(self, *args: Any, **kwargs: Any) -> None:
            pass

        def openai_client(self) -> Any:
            async def create(**request: Any) -> Any:
                await asyncio.to_thread(lambda: None)  # the connection's DNS lookup
                calls["requests"].append(request)
                calls["loops"].add(id(asyncio.get_running_loop()))
                message = SimpleNamespace(content="Let me check that for you.", tool_calls=None)
                ids = {"prompt_token_ids": [1, 2, 3], "token_ids": [4, 5]} if token_ids else {}
                usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message, model_extra=ids)], usage=usage
                )

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    class Trajectory:
        def __init__(self, **kwargs: Any) -> None:
            self.messages_and_choices = kwargs["messages_and_choices"]

        def finish(self) -> "Trajectory":
            return self

    class TrajectoryGroup:
        def __init__(self, rollouts: Any) -> None:
            self.rollouts = list(rollouts)
            self.trajectories: list[Any] = []

    async def gather_trajectory_groups(groups: list[TrajectoryGroup]) -> list[TrajectoryGroup]:
        # All at once, as ART does; max_exceptions=0, its default: the first error propagates.
        done = await asyncio.gather(*(asyncio.gather(*g.rollouts) for g in groups))
        for group, trajectories in zip(groups, done, strict=True):
            group.trajectories = list(trajectories)
        return groups

    art = ModuleType("art")
    art.TrainableModel = TrainableModel  # type: ignore[attr-defined]
    art.Trajectory = Trajectory  # type: ignore[attr-defined]
    art.TrajectoryGroup = TrajectoryGroup  # type: ignore[attr-defined]
    art.gather_trajectory_groups = gather_trajectory_groups  # type: ignore[attr-defined]
    art.dev = SimpleNamespace(InternalModelConfig=dict)  # type: ignore[attr-defined]
    art.calls = calls  # type: ignore[attr-defined]
    local = ModuleType("art.local")
    local.LocalBackend = LocalBackend  # type: ignore[attr-defined]
    return {"art": art, "art.local": local}


@pytest.fixture(autouse=True)
def server_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`train_grpo` sets these for ART's server; restore them afterwards."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")  # nothing to alias on this machine
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")


def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modules: dict[str, ModuleType]
) -> dict[str, Any]:
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    config = grpo_config(
        GPUProfile.KAGGLE_T4,
        RewardKind.VERIFIABLE,
        steps=1,
        tasks_per_step=2,
        group_size=2,
        base_model="/models/merged",
    )
    clock = SessionClock(started_at=time.time(), stop_after_s=3600, checkpoint_every_s=600)
    summary = asyncio.run(
        train_grpo(config, load_tasks()[:4], KeywordJudge(), "smoke", tmp_path / "runs", clock)
    )
    return {"summary": summary, **modules["art"].calls}  # type: ignore[attr-defined]


def test_rollouts_go_through_arts_own_client_and_carry_the_token_ids_it_trains_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = run(tmp_path, monkeypatch, fake_art(token_ids=True))

    assert result["summary"].final is not None and result["summary"].final.episodes == 4
    assert result["trained"] and len(result["trained"]) == len(result["requests"])
    assert all(r["logprobs"] is True for r in result["requests"])
    assert len(result["loops"]) == 1  # every request ran on the one event loop that owns it
    assert result["closed"] == 1


def test_a_reply_without_token_ids_stops_the_first_rollout_and_closes_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eleventh smoke's replies, caught at the first one instead of inside ART's train."""
    modules = fake_art(token_ids=False)

    with pytest.raises(RuntimeError, match="no prompt_token_ids or token_ids"):
        run(tmp_path, monkeypatch, modules)

    calls = modules["art"].calls  # type: ignore[attr-defined]
    assert calls["trained"] == [] and calls["closed"] == 1


def test_a_step_with_more_episodes_than_the_loops_free_threads_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thirteenth smoke: 8 episodes, the loop's default pool of 8 (Kaggle's 4 CPUs) with one
    held by ART. Episodes on that pool took the other 7 and waited for the loop, which waited
    for a thread to connect: nothing moved for 13.6 min."""
    modules = fake_art(token_ids=True)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    config = grpo_config(
        GPUProfile.KAGGLE_T4,
        RewardKind.VERIFIABLE,
        steps=1,
        tasks_per_step=2,
        group_size=4,
        base_model="/models/merged",
    )
    clock = SessionClock(started_at=time.time(), stop_after_s=3600, checkpoint_every_s=600)

    async def main() -> Any:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=8))
        training = train_grpo(
            config, load_tasks()[:4], KeywordJudge(), "smoke", tmp_path / "runs", clock
        )
        return await asyncio.wait_for(training, timeout=60)

    summary = asyncio.run(main())

    assert summary.final is not None and summary.final.episodes == 8
    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]


def test_each_episode_thread_knows_its_own_episode_for_the_call_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fourteenth smoke's rollout calls were recorded without their episode ids: the item is
    a context variable, and the episodes' own thread pool did not carry it."""
    seen: list[tuple[str, str] | None] = []

    def recording_run_episode(task: Any, agent: Any, *, trial: int) -> Any:
        seen.append(CURRENT_ITEM.get())
        return run_episode(task, agent, trial=trial)

    monkeypatch.setattr(art_grpo, "run_episode", recording_run_episode)
    run(tmp_path, monkeypatch, fake_art(token_ids=True))

    batch = step_batch(load_tasks()[:4], seed=0, step=0, k=2)  # what run() trains on
    expected = sorted((f"s000/{task.id}/g{g}", "verifiable") for task in batch for g in (0, 1))
    assert None not in seen
    assert sorted(item for item in seen if item is not None) == expected


def test_an_error_inside_arts_train_still_closes_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = fake_art(token_ids=True, train_error=ART_REFUSAL)

    with pytest.raises(RuntimeError, match="missing vLLM prompt_token_ids"):
        run(tmp_path, monkeypatch, modules)

    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]


def test_a_backend_that_will_not_close_is_left_after_the_limit_without_hiding_the_error() -> None:
    class Stuck:
        async def close(self) -> None:
            await asyncio.sleep(60)

    class Broken:
        async def close(self) -> None:
            raise OSError("server already gone")

    class Fine:
        async def close(self) -> None:
            pass

    assert "TimeoutError" in str(asyncio.run(close_backend(Stuck(), seconds=0.05)))
    assert "server already gone" in str(asyncio.run(close_backend(Broken())))
    assert asyncio.run(close_backend(Fine())) is None


def test_the_thread_bridge_refuses_its_own_loop_and_serves_any_other_thread() -> None:
    async def create(**request: Any) -> Any:
        return threading.get_ident(), request

    async def main() -> None:
        loop = asyncio.get_running_loop()
        bridge = LoopCompletions(SimpleNamespace(create=create), loop)
        with pytest.raises(RuntimeError, match="deadlock"):
            bridge.create(model="m")
        served_on, request = await asyncio.to_thread(bridge.create, model="m")
        assert served_on == threading.get_ident() and request == {"model": "m"}

    asyncio.run(main())
