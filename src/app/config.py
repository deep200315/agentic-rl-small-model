"""Settings from the environment (prefix ARL_). Validated once at startup."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AzureDeployment(StrEnum):
    """The owner's Azure AI Foundry deployments (ENGINEERING.md §6)."""

    DEEPSEEK = "deepseek"  # DeepSeek-V4-Pro
    GPT4O = "gpt4o"  # gpt-4o
    LUNA = "luna"  # gpt-6-luna
    SOL = "sol"  # gpt-6.1-sol


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ARL_", env_file=".env", extra="ignore", frozen=True
    )

    database_url: str = "sqlite:///./arl.db"
    # Fixed local ports (project C = folder 08), so every portfolio project can run at once.
    api_host: str = "127.0.0.1"
    api_port: Annotated[int, Field(gt=0, lt=65536)] = 8008
    web_port: Annotated[int, Field(gt=0, lt=65536)] = 5108
    data_dir: Path = Path(".arl")
    # Experiment logs (runlog, ENGINEERING.md §11): raw runs here, committed copies in results/.
    runs_dir: Path = Path("runs")
    # Real model calls allowed in total, across restarts. 0 means fakes only.
    hard_limit: Annotated[int, Field(ge=0)] = 0
    ledger_path: Path = Path(".arl/llm_ledger.json")
    request_timeout_s: Annotated[float, Field(gt=0)] = 60.0
    # The frontier API model the trained model is compared with: one of the owner's Azure
    # deployments, read from azure_env_file (keys as SecretStr, never printed), or any
    # OpenAI-compatible endpoint given by the ARL_FRONTIER_BASE_URL / _MODEL / _API_KEY below.
    frontier_deployment: AzureDeployment | None = None
    azure_env_file: Path = Path("../.env.azure")
    frontier_base_url: str | None = None
    frontier_model: str | None = None
    frontier_api_key: SecretStr | None = None
    # USD per 1M tokens, from the provider's price page (name it in frontier_price_source).
    frontier_usd_per_m_prompt: Annotated[float, Field(ge=0)] = 0.0
    frontier_usd_per_m_completion: Annotated[float, Field(ge=0)] = 0.0
    frontier_price_source: str = ""
    frontier_price_date: str = ""  # ISO date the prices were read
    # The trained model, served with vLLM on the GPU host (gpu/serve_policy.sh).
    policy_base_url: str | None = None
    policy_model: str | None = None
    # GPU price in USD/hour for cost per ticket: the vast.ai instance's real `dph`, or, for free
    # Kaggle hours, a reference rate the owner picks (name it in gpu_price_source).
    gpu_usd_per_hour: Annotated[float, Field(ge=0)] = 0.0
    gpu_price_source: str = ""
    # One GPU session's wall clock (Kaggle sessions end at 12 h): the stage script exports the
    # session's start (epoch seconds); training checkpoints every checkpoint_minutes and stops
    # itself before session_stop_hours, leaving time to write results.
    session_started_at: float | None = None
    session_stop_hours: Annotated[float, Field(gt=0)] = 10.5
    checkpoint_minutes: Annotated[float, Field(gt=0)] = 30.0
    # Optional model-played customer (default: Kaavali's scripted customer, no model calls).
    simulator_base_url: str | None = None
    simulator_model: str | None = None
    # LLM judge for the judge and mix rewards (OpenAI-compatible; self-hosted by default).
    judge_base_url: str | None = None
    judge_model: str | None = None
    judge_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
