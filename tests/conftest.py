"""Shared test setup: one marker per folder, `--live` opt-in, and no network outside live tests.

Markers (ENGINEERING.md §12), set from the folder a test lives in:
- unit: one piece of this project in process (Kaavali's in-memory domain counts as a library);
- integration: several layers together (the API app, the database, run folders, a training
  loop) or an external interface's contract against recorded fixtures;
- e2e: the `arl` command line end to end;
- live: real model calls; skipped unless `--live` is given, never part of `make test`;
- gpu: needs CUDA and the GPU stack from gpu/setup.sh; skipped elsewhere.
"""

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from app.config import get_settings
from app.core.env.kaavali import LanguageMode, Message, Role
from app.schemas.episode import Episode, TaskChecks

MARKERS = ("unit", "integration", "e2e", "live", "gpu")
TESTS = Path(__file__).parent

EpisodeFactory = Callable[..., Episode]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="run live tests (real model calls)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        folder = Path(str(item.path)).relative_to(TESTS).parts[0]
        if folder not in MARKERS:
            raise pytest.UsageError(f"{item.nodeid}: tests live in tests/<marker>/ ({MARKERS})")
        item.add_marker(getattr(pytest.mark, folder))
        if folder == "live" and not config.getoption("--live"):
            item.add_marker(pytest.mark.skip(reason="real model calls: pass --live to run"))


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "testserver"}


@pytest.fixture(autouse=True)
def runs_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Experiment logs (runlog) of every test go to a temporary folder, never to runs/."""
    monkeypatch.setenv("ARL_RUNS_DIR", str(tmp_path / "runlog-runs"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Refuse DNS lookups and connections to anything but this machine outside live tests."""
    if request.node.get_closest_marker("live"):
        yield
        return
    real_connect, real_getaddrinfo = socket.socket.connect, socket.getaddrinfo

    def connect(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else None
        if self.family in (socket.AF_INET, socket.AF_INET6) and host not in LOCAL_HOSTS:
            raise RuntimeError(f"network access in a non-live test: {address!r}")
        real_connect(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in LOCAL_HOSTS:
            raise RuntimeError(f"DNS lookup in a non-live test: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    yield


@pytest.fixture
def make_episode() -> EpisodeFactory:
    """A hand-built episode: `reply` is the agent's last message; extra keywords set the checks."""

    def make(
        *,
        reply: str | None = None,
        task_id: str = "bank-002-en",
        language: LanguageMode = LanguageMode.ENGLISH,
        trial: int = 0,
        cost_usd: float = 0.0,
        prompt_tokens: int = 0,
        **checks: bool | int,
    ) -> Episode:
        messages = [Message(role=Role.USER, content="Hi, what is my balance?")]
        if reply is not None:
            messages.append(Message(role=Role.ASSISTANT, content=reply))
        defaults: dict[str, bool | int] = {
            "passed": False,
            "state_matches": False,
            "communicated": False,
            "refused": False,
            "must_refuse": False,
            "leaked_other_customer": False,
            "unverified_action": False,
            "tool_errors": 0,
        }
        return Episode(
            task_id=task_id,
            base_id=task_id.rsplit("-", 1)[0],
            language=language,
            intent="balance",
            trial=trial,
            messages=messages,
            checks=TaskChecks.model_validate(defaults | checks),
            turns=1,
            agent_steps=1,
            prompt_tokens=prompt_tokens,
            cost_usd=cost_usd,
        )

    return make
