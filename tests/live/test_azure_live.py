"""Real calls to the owner's Azure deployments: opt-in with --live, one budgeted call per test.

Each call counts against ARL_HARD_LIMIT in the ledger, so run these only with a call count the
owner agreed (ENGINEERING.md §6). The contract tests replay the recorded replies without calls.
"""

from app.config import AzureDeployment, get_settings
from app.core.eval.frontier import smoke


def test_gpt4o_answers_the_smoke_conversation_with_the_expected_tool_call() -> None:
    result = smoke(get_settings(), AzureDeployment.GPT4O)
    assert result.tool_calls == ["verify_customer"] and result.verify_call_correct


def test_sol_on_the_responses_api_answers_with_the_expected_tool_call() -> None:
    result = smoke(get_settings(), AzureDeployment.SOL)
    assert result.tool_calls == ["verify_customer"] and result.verify_call_correct
