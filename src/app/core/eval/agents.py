"""The agents, judge and customer an evaluation or a GPU run can use, built from settings."""

from enum import StrEnum

from app.config import Settings
from app.core.env.environment import CustomerFactory
from app.core.env.kaavali import (
    Customer,
    Endpoint,
    LLMCustomer,
    OpenAICompatAgent,
    Task,
)
from app.core.eval.client import ConfigError, chat_client, make_client
from app.core.eval.frontier import azure_endpoint, chat_agent
from app.core.rewards.judge import Judge, KeywordJudge, LLMJudge
from app.core.runlog_io import Recorder


class JudgeChoice(StrEnum):
    FAKE = "fake"
    LLM = "llm"


class CustomerChoice(StrEnum):
    SCRIPTED = "scripted"
    LLM = "llm"


def frontier_agent(settings: Settings, recorder: Recorder | None = None) -> OpenAICompatAgent:
    if settings.frontier_deployment is not None:
        endpoint = azure_endpoint(settings, settings.frontier_deployment)
        return chat_agent(endpoint, settings, recorder)
    if not settings.frontier_base_url or not settings.frontier_model:
        raise ConfigError(
            "set ARL_FRONTIER_DEPLOYMENT (an Azure deployment) or ARL_FRONTIER_BASE_URL and "
            "ARL_FRONTIER_MODEL first"
        )
    endpoint = Endpoint(
        base_url=settings.frontier_base_url,
        model=settings.frontier_model,
        api_key=settings.frontier_api_key,
        timeout_s=settings.request_timeout_s,
        usd_per_m_prompt=settings.frontier_usd_per_m_prompt,
        usd_per_m_completion=settings.frontier_usd_per_m_completion,
    )
    client = chat_client(endpoint, settings, recorder, provider="openai-compatible")
    return OpenAICompatAgent(client, settings.frontier_model)


def policy_agent(settings: Settings, recorder: Recorder | None = None) -> OpenAICompatAgent:
    """The trained model behind vLLM on the GPU host (priced by GPU time, not tokens)."""
    client = make_client(
        settings,
        settings.policy_base_url,
        settings.policy_model,
        "POLICY",
        recorder=recorder,
        provider="vllm",
    )
    return OpenAICompatAgent(client, client.endpoint.model)


def make_judge(settings: Settings, choice: JudgeChoice, recorder: Recorder | None = None) -> Judge:
    if choice is JudgeChoice.FAKE:
        return KeywordJudge()
    return LLMJudge(
        make_client(
            settings,
            settings.judge_base_url,
            settings.judge_model,
            "JUDGE",
            settings.judge_api_key,
            recorder=recorder,
            provider="vllm",
        )
    )


def customer_factory(
    settings: Settings, choice: CustomerChoice, recorder: Recorder | None = None
) -> CustomerFactory | None:
    """None means the environment's default: Kaavali's scripted customer, no model calls."""
    if choice is CustomerChoice.SCRIPTED:
        return None
    client = make_client(
        settings,
        settings.simulator_base_url,
        settings.simulator_model,
        "SIMULATOR",
        recorder=recorder,
    )

    def make(task: Task) -> Customer:
        return LLMCustomer(task, client)

    return make
