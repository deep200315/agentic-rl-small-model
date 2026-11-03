"""The budgeted client every real model call goes through, and the error for missing settings."""

from pydantic import SecretStr

from app.config import Settings
from app.core.env.kaavali import CallBudget, ChatClient, Endpoint
from app.core.runlog_io import LoggedChatClient, Recorder


class ConfigError(ValueError):
    pass


def budget(settings: Settings) -> CallBudget:
    """ARL_HARD_LIMIT real calls in total, counted in a ledger file that survives restarts."""
    return CallBudget(settings.hard_limit, settings.ledger_path)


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
