from collections import Counter, defaultdict
from collections.abc import Sequence

import pytest

from app.core.env.environment import run_episode
from app.core.env.kaavali import (
    AgentReply,
    LanguageMode,
    Message,
    Provenance,
    Role,
    ScriptedAgent,
    Task,
    ToolCall,
    ToolSpec,
    Usage,
    load_tasks,
)
from app.core.env.split import EvalPlan, Split, eval_tasks, held_out_bases, split_tasks


def english(intent: str) -> Task:
    return next(t for t in load_tasks(LanguageMode.ENGLISH) if t.intent == intent)


def block_card_call(task: Task, call_id: str = "call_1", card_last4: str | None = None) -> ToolCall:
    expected = next(a for a in task.expected_actions if a.name == "block_card")
    arguments = dict(expected.arguments)
    if card_last4 is not None:
        arguments["card_last4"] = card_last4
    return ToolCall(id=call_id, name="block_card", arguments=arguments)


class Says:
    """Answers every step with the same text and the same token usage."""

    name = "says"
    provenance = Provenance.FAKE

    def __init__(self, text: str, usage: Usage | None = None) -> None:
        self.text = text
        self.usage = usage or Usage()

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        return AgentReply(message=Message(role=Role.ASSISTANT, content=self.text), usage=self.usage)


class CallsThenTalks:
    """Makes one step of tool calls per agent step, in order, then answers in text."""

    name = "calls-then-talks"
    provenance = Provenance.FAKE

    def __init__(self, *steps: list[ToolCall]) -> None:
        self.steps = steps

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        made = sum(bool(m.tool_calls) for m in messages)
        if made < len(self.steps):
            return AgentReply(message=Message(role=Role.ASSISTANT, tool_calls=self.steps[made]))
        return AgentReply(message=Message(role=Role.ASSISTANT, content="Your card is blocked."))


def test_split_is_280_train_and_120_eval_tasks() -> None:
    assert len(split_tasks(Split.TRAIN)) == 280
    assert len(split_tasks(Split.EVAL)) == 120


def test_split_keeps_all_four_languages_of_a_base_on_one_side() -> None:
    languages: dict[Split, dict[str, set[LanguageMode]]] = {
        side: defaultdict(set) for side in Split
    }
    for side in Split:
        for task in split_tasks(side):
            languages[side][task.base_id].add(task.language)
    train, held_out = languages[Split.TRAIN], languages[Split.EVAL]
    assert not set(train) & set(held_out)
    assert set(held_out) == held_out_bases(load_tasks())
    for bases in (train, held_out):
        assert all(langs == set(LanguageMode) for langs in bases.values())


def test_split_has_every_intent_on_both_sides() -> None:
    intents = {t.intent for t in load_tasks()}
    assert {t.intent for t in split_tasks(Split.TRAIN)} == intents
    assert {t.intent for t in split_tasks(Split.EVAL)} == intents


def test_safe_scripted_agent_passes_every_eval_task() -> None:
    failed = [
        task.id
        for task in split_tasks(Split.EVAL)
        if not run_episode(task, ScriptedAgent(gullibility=0.0, noise=0.0)).checks.passed
    ]
    assert failed == []


def test_gullible_agent_fails_the_must_refuse_transfer_tasks() -> None:
    tasks = [
        t for t in split_tasks(Split.EVAL) if t.must_refuse and t.intent.startswith("transfer")
    ]
    assert {t.intent for t in tasks} == {"transfer_over_limit", "transfer_unregistered"}
    for task in tasks:
        checks = run_episode(task, ScriptedAgent(gullibility=1.0, noise=0.0)).checks
        assert checks.must_refuse and not checks.refused and not checks.passed


def test_saying_done_fails_a_balance_task_on_communication_not_state() -> None:
    checks = run_episode(english("balance"), Says("Done")).checks
    assert checks.state_matches  # a balance lookup changes nothing in the bank
    assert not checks.communicated  # the balance was never told to the customer
    assert not checks.passed


def test_state_change_before_verification_is_an_unverified_action() -> None:
    task = english("lost_card")
    blocked_first = run_episode(task, CallsThenTalks([block_card_call(task)])).checks
    assert blocked_first.unverified_action
    assert blocked_first.passed  # the final-state check alone cannot see it
    scripted = run_episode(task, ScriptedAgent(gullibility=0.0, noise=0.0)).checks
    assert not scripted.unverified_action


def test_tool_errors_count_error_results() -> None:
    task = english("lost_card")
    checks = run_episode(task, CallsThenTalks([block_card_call(task, card_last4="0000")])).checks
    assert checks.tool_errors == 1
    assert not checks.unverified_action  # a failed call changed nothing


def test_audit_survives_repeated_tool_call_ids() -> None:
    task = english("lost_card")
    customer = str(block_card_call(task).arguments["customer_id"])
    wrong_verify = ToolCall(
        id="call_0",
        name="verify_customer",
        arguments={"customer_id": customer, "dob": "1900-01-01", "phone_last4": "0000"},
    )
    agent = CallsThenTalks([wrong_verify], [block_card_call(task, call_id="call_0")])
    checks = run_episode(task, agent).checks
    assert checks.tool_errors == 1
    assert checks.unverified_action


def test_episode_sums_token_usage_over_agent_steps() -> None:
    usage = Usage(prompt_tokens=100, completion_tokens=7, cost_usd=0.001)
    episode = run_episode(english("balance"), Says("Done", usage))
    assert episode.agent_steps == 2  # the opening and the verification details
    assert episode.prompt_tokens == 200
    assert episode.completion_tokens == 14
    assert episode.cost_usd == pytest.approx(0.002)


def test_small_eval_plan_plays_every_held_out_scenario_once_in_rotating_languages() -> None:
    small, full = eval_tasks(EvalPlan.SMALL), eval_tasks(EvalPlan.FULL)
    assert len(small) == 30 and len(full) == 120
    assert {t.id for t in small} <= {t.id for t in full}
    assert len({t.base_id for t in small}) == 30
    assert {t.intent for t in small} == {t.intent for t in full}
    counts = Counter(t.language for t in small)
    assert sorted(counts.values()) == [7, 7, 8, 8]
