"""The owner's Azure AI Foundry endpoints file (`.env.azure`, ENGINEERING.md §6) as settings.

Keys stay `SecretStr`; nothing here prints, logs or copies a value.
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import AzureDeployment

# (base URL, API key, deployment) variable names per deployment, as in ENGINEERING.md §6.
VARIABLES = {
    AzureDeployment.DEEPSEEK: (
        "AZURE_DEEPSEEK_BASE_URL",
        "AZURE_DEEPSEEK_API_KEY",
        "AZURE_DEEPSEEK_DEPLOYMENT",
    ),
    AzureDeployment.GPT4O: (
        "AZURE_GPT4O_BASE_URL",
        "AZURE_GPT4O_API_KEY",
        "AZURE_GPT4O_DEPLOYMENT",
    ),
    AzureDeployment.LUNA: ("AZURE_GPT6_BASE_URL", "AZURE_GPT6_API_KEY", "AZURE_LUNA_DEPLOYMENT"),
    AzureDeployment.SOL: ("AZURE_GPT6_BASE_URL", "AZURE_GPT6_API_KEY", "AZURE_SOL_DEPLOYMENT"),
}


class AzureEnv(BaseSettings):
    """The variables of `.env.azure`. Unknown variables in the file are ignored."""

    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    azure_deepseek_base_url: str | None = None
    azure_deepseek_api_key: SecretStr | None = None
    azure_deepseek_deployment: str | None = None
    azure_gpt4o_base_url: str | None = None
    azure_gpt4o_api_key: SecretStr | None = None
    azure_gpt4o_deployment: str | None = None
    azure_gpt6_base_url: str | None = None
    azure_gpt6_api_key: SecretStr | None = None
    azure_luna_deployment: str | None = None
    azure_sol_deployment: str | None = None
