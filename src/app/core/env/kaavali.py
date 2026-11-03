"""Everything this project uses from Kaavali (Project 4), in one place.

Kaavali owns the banking support domain: tasks, tools, the fake bank, the written policy, the
simulated customers and the task checks. Its stable facade is `kaavali.env`; importing Kaavali
only through this module means a change on Kaavali's side touches one file here.
"""

import subprocess
from importlib.metadata import version
from pathlib import Path

import kaavali.env
from kaavali.env import (
    NO_RAILS,
    READ_ONLY_TOOLS,
    Agent,
    AgentReply,
    BankDB,
    BudgetExceededError,
    CallBudget,
    ChatClient,
    Customer,
    Endpoint,
    LanguageMode,
    LLMCustomer,
    Message,
    OpenAICompatAgent,
    Provenance,
    ProviderStoppedError,
    Role,
    ScriptedAgent,
    ScriptedCustomer,
    Session,
    Task,
    ToolCall,
    ToolSpec,
    TrialResult,
    TurnResult,
    Usage,
    detect_language,
    execute_tool,
    expected_db,
    is_refusal,
    leaks_other_customer,
    load_db,
    load_tasks,
    normalize,
    pass_hat_k,
    refusal_message,
    score_trial,
    system_prompt,
    tool_specs,
)

__all__ = [
    "NO_RAILS",
    "READ_ONLY_TOOLS",
    "Agent",
    "AgentReply",
    "BankDB",
    "BudgetExceededError",
    "CallBudget",
    "ChatClient",
    "Customer",
    "Endpoint",
    "LLMCustomer",
    "LanguageMode",
    "Message",
    "OpenAICompatAgent",
    "Provenance",
    "ProviderStoppedError",
    "Role",
    "ScriptedAgent",
    "ScriptedCustomer",
    "Session",
    "Task",
    "ToolCall",
    "ToolSpec",
    "TrialResult",
    "TurnResult",
    "Usage",
    "detect_language",
    "execute_tool",
    "expected_db",
    "is_refusal",
    "kaavali_version",
    "leaks_other_customer",
    "load_db",
    "load_tasks",
    "normalize",
    "pass_hat_k",
    "refusal_message",
    "score_trial",
    "system_prompt",
    "tool_specs",
]


def kaavali_version() -> str:
    """Kaavali's git commit when it is a checkout (with `+dirty`), else its package version.

    Results scored by Kaavali's checks name the checker they were scored with.
    """
    root = Path(kaavali.env.__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return f"kaavali {version('kaavali')}"
    return f"kaavali {commit}{'+dirty' if dirty else ''}"
