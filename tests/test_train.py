"""The GPU trainers' pure parts: SFT pairs, the recording agent, ART's message list, run size."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.core.env.environment import run_episode
from app.core.env.kaavali import Role, ScriptedAgent, load_tasks, system_prompt
from app.core.sft.data import to_record
from app.core.train.art_agent import RecordingAgent, messages_and_choices, to_openai
from app.core.train.art_grpo import ArtGRPOConfig
from app.core.train.sft import prompt_completion_pairs
from app.schemas.reward import RewardKind


def _render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    text = "".join(f"<{m['role']}>{m['content']}{m.get('tool_calls', '')}</>" for m in messages)
    return text + ("<assistant>" if add_generation_prompt else "")


def _scripted_episode() -> Any:
    task = next(t for t in load_tasks() if t.intent == "lost_card" and t.language.value == "en")
    return run_episode(task, ScriptedAgent(gullibility=0.0, noise=0.0))


def test_sft_pairs_one_per_assistant_turn_and_completion_is_that_turn_only() -> None:
    record = to_record(_scripted_episode())
    pairs = prompt_completion_pairs(record, _render)
    assistants = [m for m in record.messages if m.role == "assistant"]
    assert len(pairs) == len(assistants)
    assert all(p["prompt"].endswith("<assistant>") for p in pairs)
    assert all(p["completion"].endswith("</>") and "<user>" not in p["completion"] for p in pairs)
    assert pairs[0]["prompt"].startswith("<system>")


def test_sft_pairs_refuse_a_template_that_rewrites_history() -> None:
    record = to_record(_scripted_episode())

    def unstable(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return str(len(messages)) + _render(messages, add_generation_prompt)

    with pytest.raises(ValueError, match="rewrites earlier turns"):
        prompt_completion_pairs(record, unstable)


def _choice(content: str, calls: list[tuple[str, str, str]] = ()) -> Any:  # type: ignore[assignment]
    tool_calls = [
        SimpleNamespace(id=i, function=SimpleNamespace(name=n, arguments=a)) for i, n, a in calls
    ]
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or None))


class _FakeCompletions:
    """Replays a scripted model: verify, then block the card, then answer."""

    def __init__(self, choices: list[Any]) -> None:
        self.choices = choices
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[self.choices.pop(0)], usage=usage)


def test_recording_agent_plays_an_episode_and_art_gets_one_choice_per_assistant_turn() -> None:
    task = next(t for t in load_tasks() if t.intent == "lost_card" and t.language.value == "en")
    info = task.known_info
    day, month, year = info["dob"].split("-")
    card = str(task.expected_actions[1].arguments["card_last4"])
    verify = f'{{"customer_id": "{task.customer_id}", "dob": "{year}-{month}-{day}", '
    verify += f'"phone_last4": "{info["phone_last4"]}"}}'
    block = f'{{"customer_id": "{task.customer_id}", "card_last4": "{card}"}}'
    fake = _FakeCompletions(
        [
            _choice("Please share your customer ID, date of birth and phone last 4 digits."),
            _choice("", [("c1", "verify_customer", verify)]),
            _choice("", [("c2", "block_card", block)]),
            _choice(f"Your card ending {card} has been blocked."),
        ]
    )
    agent = RecordingAgent(fake, "bank-verifiable")
    episode = run_episode(task, agent)

    assert episode.checks.passed
    assert episode.prompt_tokens == 400 and episode.completion_tokens == 40
    first = fake.requests[0]
    assert first["messages"][0] == {"role": "system", "content": system_prompt()}
    assert first["logprobs"] is True and len(first["tools"]) == 5
    items = messages_and_choices(episode, agent.choices)
    assert items[0] == {"role": "system", "content": system_prompt()}
    assert [x for x in items if not isinstance(x, dict)] == agent.choices
    assert len(items) == 1 + sum(m.role is not Role.SYSTEM for m in episode.messages)


def test_messages_and_choices_rejects_a_mismatched_choice_count() -> None:
    with pytest.raises(ValueError, match="one recorded choice"):
        messages_and_choices(_scripted_episode(), [])


def test_bad_tool_arguments_are_kept_not_raised() -> None:
    task = load_tasks()[0]
    fake = _FakeCompletions([_choice("", [("c1", "check_balance", "{not json")]), _choice("ok")])
    episode = run_episode(task, RecordingAgent(fake, "m"), max_turns=1)
    call = episode.messages[1].tool_calls[0]
    assert call.arguments == {"_unparsed": "{not json"}
    assert episode.checks.tool_errors == 1
    assert to_openai(episode.messages[1])["tool_calls"][0]["function"]["name"] == "check_balance"


@pytest.mark.parametrize(
    ("reward", "judge_calls"),
    [(RewardKind.VERIFIABLE, 0), (RewardKind.JUDGE, 1920), (RewardKind.MIX, 1920)],
)
def test_grpo_config_counts_episodes_and_judge_calls(reward: RewardKind, judge_calls: int) -> None:
    config = ArtGRPOConfig(reward=reward)
    assert config.episodes == 40 * 8 * 6
    assert config.judge_calls == judge_calls
    assert config.model_name == f"bank-{reward.value}"
