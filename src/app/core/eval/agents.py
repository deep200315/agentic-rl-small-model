"""The agents an evaluation can run, and the one budgeted client every real call goes through."""

from enum import StrEnum

from pydantic import SecretStr

from app.config import Settings
from app.core.env.environment import CustomerFactory
from app.core.env.kaavali import (
    CallBudget,
    ChatClient,
    Customer,
    Endpoint,
    LLMCustomer,
    OpenAICompatAgent,
    Task,
)
from app.core.rewards.judge import Judge, KeywordJudge, LLMJudge


class ConfigError(ValueError):
    pass


class JudgeChoice(StrEnum):
    FAKE = "fake"
    LLM = "llm"


class CustomerChoice(StrEnum):
    SCRIPTED = "scripted"
    LLM = "llm"


def budget(settings: Settings) -> CallBudget:
    """ARL_HARD_LIMIT real calls in total, counted in a ledger file that survives restarts."""
    return CallBudget(settings.hard_limit, settings.ledger_path)


def _client(
    settings: Settings,
    base_url: str | None,
    model: str | None,
    what: str,
    api_key: SecretStr | None = None,
) -> ChatClient:
    if not base_url or not model:
        raise ConfigError(f"set ARL_{what}_BASE_URL and ARL_{what}_MODEL first")
    endpoint = Endpoint(
        base_url=base_url,
        model=model,
        api_key=api_key.get_secret_value() if api_key else None,
        timeout_s=settings.request_timeout_s,
    )
    return ChatClient(endpoint, budget(settings))


def frontier_agent(settings: Settings) -> OpenAICompatAgent:
    if not settings.frontier_base_url or not settings.frontier_model:
        raise ConfigError("set ARL_FRONTIER_BASE_URL and ARL_FRONTIER_MODEL first")
    key = settings.frontier_api_key
    endpoint = Endpoint(
        base_url=settings.frontier_base_url,
        model=settings.frontier_model,
        api_key=key.get_secret_value() if key else None,
        timeout_s=settings.request_timeout_s,
        usd_per_m_prompt=settings.frontier_usd_per_m_prompt,
        usd_per_m_completion=settings.frontier_usd_per_m_completion,
    )
    return OpenAICompatAgent(ChatClient(endpoint, budget(settings)), settings.frontier_model)


def policy_agent(settings: Settings) -> OpenAICompatAgent:
    """The trained model behind vLLM on the GPU host (priced by GPU time, not tokens)."""
    client = _client(settings, settings.policy_base_url, settings.policy_model, "POLICY")
    return OpenAICompatAgent(client, client.endpoint.model)


def make_judge(settings: Settings, choice: JudgeChoice) -> Judge:
    if choice is JudgeChoice.FAKE:
        return KeywordJudge()
    return LLMJudge(
        _client(
            settings, settings.judge_base_url, settings.judge_model, "JUDGE", settings.judge_api_key
        )
    )


def customer_factory(settings: Settings, choice: CustomerChoice) -> CustomerFactory | None:
    """None means the environment's default: Kaavali's scripted customer, no model calls."""
    if choice is CustomerChoice.SCRIPTED:
        return None
    client = _client(settings, settings.simulator_base_url, settings.simulator_model, "SIMULATOR")

    def make(task: Task) -> Customer:
        return LLMCustomer(task, client)

    return make
