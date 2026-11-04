"""The budgeted client every real model call goes through, and the error for missing settings."""

import threading

from pydantic import SecretStr

from app.config import Settings
from app.core.env.kaavali import CallBudget, ChatClient, Endpoint, Ledger
from app.core.runlog_io import LoggedChatClient, Recorder


class ConfigError(ValueError):
    pass


class LockedCallBudget(CallBudget):
    """Kaavali's call budget, safe to share between threads.

    Each update reads the ledger file and writes it back (kaavali/core/llm/budget.py:40-73), so
    two threads at once could both pass the HARD_LIMIT check, or one could lose the other's
    call; and a read during a write can see a half-written file. The evaluation runs several
    episodes at once, so every ledger read and update in this process holds one lock."""

    _lock = threading.RLock()  # reserve and record_status read the ledger inside it

    def load(self) -> Ledger:
        with self._lock:
            return super().load()

    def reserve(self, purpose: str, model: str) -> int:
        with self._lock:
            return super().reserve(purpose, model)

    def record_status(self, index: int, status: int) -> None:
        with self._lock:
            super().record_status(index, status)


def budget(settings: Settings) -> CallBudget:
    """ARL_HARD_LIMIT real calls in total, counted in a ledger file that survives restarts."""
    return LockedCallBudget(settings.hard_limit, settings.ledger_path)


def chat_client(
    endpoint: Endpoint, settings: Settings, recorder: Recorder | None, provider: str
) -> ChatClient:
    """The budgeted client; inside a run, one that also writes a call record per call."""
    if recorder is None:
        return ChatClient(endpoint, budget(settings))
    return LoggedChatClient(endpoint, budget(settings), recorder, provider=provider)


def make_client(
    settings: Settings,
    base_url: str | None,
    model: str | None,
    what: str,
    api_key: SecretStr | None = None,
    recorder: Recorder | None = None,
    provider: str = "openai-compatible",
) -> ChatClient:
    if not base_url or not model:
        raise ConfigError(f"set ARL_{what}_BASE_URL and ARL_{what}_MODEL first")
    endpoint = Endpoint(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=settings.request_timeout_s,
    )
    return chat_client(endpoint, settings, recorder, provider)
