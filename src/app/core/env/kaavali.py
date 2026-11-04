"""Everything this project uses from Kaavali (Project 4), in one place.

Kaavali owns the banking support domain: tasks, tools, the fake bank, the written policy, the
simulated customers and the task checks. Its stable facade is `kaavali.env`; importing Kaavali
only through this module means a change on Kaavali's side touches one file here.
"""

import subprocess
from importlib.metadata import version
from pathlib import Path

import kaavali.env

# Not in Kaavali's facade: the type of what CallBudget.load returns, which the thread-safe budget
# (app/core/eval/client.py) overrides. It lives where the facade's CallBudget comes from.
from kaavali.core.llm.budget import Ledger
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
from pydantic import BaseModel, ConfigDict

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
    "GitCheckout",
    "LLMCustomer",
    "LanguageMode",
    "Ledger",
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
    "git_checkout",
    "is_refusal",
    "kaavali_checkout",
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


class GitCheckout(BaseModel):
    """A git working tree: where it is, its HEAD commit, and its uncommitted changes."""

    model_config = ConfigDict(frozen=True)

    root: Path
    commit: str  # full sha of HEAD
    changed: list[str]  # `git status --porcelain` lines; empty when the tree is clean

    @property
    def clean(self) -> bool:
        return not self.changed


def git_checkout(path: Path) -> GitCheckout | None:
    """The git working tree containing `path`, or None when it is not in one (or git is absent)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, check=True, text=True
        ).stdout

    try:
        root = Path(git("rev-parse", "--show-toplevel").strip())
        commit = git("rev-parse", "HEAD").strip()
        changed = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return None
    return GitCheckout(root=root, commit=commit, changed=changed)


def kaavali_checkout() -> GitCheckout | None:
    """The checkout the imported Kaavali comes from (None for an installed package)."""
    return git_checkout(Path(kaavali.env.__file__).resolve().parent)


def kaavali_version() -> str:
    """Kaavali's git commit when it is a checkout (with `+dirty`), else its package version.

    Results scored by Kaavali's checks name the checker they were scored with.
    """
    checkout = kaavali_checkout()
    if checkout is None:
        return f"kaavali {version('kaavali')}"
    return f"kaavali {checkout.commit[:7]}{'' if checkout.clean else '+dirty'}"
