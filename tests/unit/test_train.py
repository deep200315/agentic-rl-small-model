"""The GPU trainers' pure parts: SFT pairs, the recording agent, ART's message list, run size."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.env.environment import run_episode
from app.core.env.kaavali import Role, ScriptedAgent, load_tasks, system_prompt
from app.core.sft.data import to_record
from app.core.train.art_agent import RecordingAgent, messages_and_choices, to_openai
from app.core.train.art_grpo import (
    LOSS_FN,
    ArtGRPOConfig,
    eval_run_name,
    internal_config,
    train_kwargs,
    trainable_model_kwargs,
    update_fields,
)
from app.core.train.profiles import GPUProfile, grpo_config, sft_config
from app.core.train.session import SessionClock
from app.core.train.sft import (
    QWEN_INSTRUCTION_PART,
    QWEN_RESPONSE_PART,
    SFTRunConfig,
    checkpointing_state,
    conversation_texts,
    length_report,
    merged_path,
    over_memory_limit,
    peft_kwargs,
    point_adapter_at_base,
    prompt_completion_pairs,
    resolve_precision,
    response_spans,
    step_control,
    trainer_kwargs,
    unsloth_load_kwargs,
)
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


def _qwen_like(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    """Qwen's chat template in miniature: tool results are user turns wrapped in tags."""
    parts = []
    for m in messages:
        if m["role"] == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>{m['content']}</tool_response>")
        else:
            calls = "".join(f"<tool_call>{c}</tool_call>" for c in m.get("tool_calls", []))
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}{calls}")
    text = "".join(f"{p}<|im_end|>\n" for p in parts)
    return text + (QWEN_RESPONSE_PART if add_generation_prompt else "")


def test_response_spans_are_what_follows_each_assistant_header_up_to_the_next_user_turn() -> None:
    text = (
        "<|im_start|>system\nrules<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\ncall<|im_end|>\n<|im_start|>user\n<tool_response>r"
        "</tool_response><|im_end|>\n<|im_start|>assistant\ndone<|im_end|>\n"
    )
    assert response_spans(text) == ["call<|im_end|>\n", "done<|im_end|>\n"]
    assert response_spans("no assistant here") == []
    assert QWEN_INSTRUCTION_PART == "<|im_start|>user\n"


def test_conversation_texts_train_on_every_assistant_turn_and_nothing_else() -> None:
    record = to_record(_scripted_episode())
    [row] = conversation_texts([record], _qwen_like)
    spans = response_spans(row["text"])
    assistants = [m for m in record.messages if m.role == "assistant"]
    assert len(spans) == len(assistants) >= 2
    for span, message in zip(spans, assistants, strict=True):
        assert message.content in span
        for call in message.tool_calls or []:
            assert call.function.name in span
    assert not any("<tool_response>" in s or system_prompt()[:40] in s for s in spans)


def test_conversation_texts_refuse_a_template_without_the_assistant_header() -> None:
    record = to_record(_scripted_episode())
    with pytest.raises(ValueError, match="the response-only loss would be wrong"):
        conversation_texts([record], _render)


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


def test_precision_auto_picks_fp16_without_bf16_and_bf16_is_refused_on_a_t4() -> None:
    assert resolve_precision("auto", bf16_supported=False) == "fp16"
    assert resolve_precision("auto", bf16_supported=True) == "bf16"
    assert resolve_precision("fp16", bf16_supported=True) == "fp16"
    with pytest.raises(ValueError, match="no bf16"):
        resolve_precision("bf16", bf16_supported=False)


def test_sft_step_control_saves_on_time_and_stops_before_the_limit() -> None:
    now = [0.0]
    clock = SessionClock(
        started_at=0.0, stop_after_s=3600, checkpoint_every_s=1800, clock=lambda: now[0]
    )
    now[0] = 600
    assert step_control(clock, 60) == (False, False)
    now[0] = 1800
    assert step_control(clock, 60) == (True, False)  # 30 minutes since the start: save
    clock.mark_saved()
    now[0] = 3600 - 600 - 1.5 * 60 + 1  # one more 60 s step would cut into the 10-min margin
    assert step_control(clock, 60) == (True, True)


def test_kaggle_profile_is_fp16_4bit_and_splits_the_two_t4s_by_reward() -> None:
    sft = sft_config(GPUProfile.KAGGLE_T4)
    assert (sft.precision, sft.load_in_4bit) == ("fp16", True)
    verifiable = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE)
    assert (verifiable.gpu_mode, verifiable.load_in_4bit) == ("dedicated", True)
    judge = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.JUDGE, steps=3)
    assert (judge.gpu_mode, judge.max_seq_length, judge.steps) == ("shared", 4096, 3)


def test_kaggle_sft_trains_one_checkpointed_conversation_at_a_time_under_the_cap() -> None:
    """The settings the second smoke lacked: what the T4 SFT step is built with."""
    config = sft_config(GPUProfile.KAGGLE_T4)
    args = trainer_kwargs(config, "fp16", Path("out/trainer"))
    assert args["gradient_checkpointing"] is True  # Unsloth's trainer copies it to every layer
    assert (args["per_device_train_batch_size"], args["gradient_accumulation_steps"]) == (1, 16)
    assert args["max_length"] == 3072 and (args["fp16"], args["bf16"]) == (True, False)
    assert args["dataset_text_field"] == "text" and "completion_only_loss" not in args
    assert peft_kwargs(config)["use_gradient_checkpointing"] == "unsloth"
    assert unsloth_load_kwargs(config) == {"max_seq_length": 3072, "load_in_4bit": True}
    assert config.memory_limit_gib == 13.0
    # The cap covers every training conversation: 2,644 tokens at most with Qwen3's tokenizer
    # (measured 2026-11-03); tests/gpu checks the real records on the GPU host.
    assert config.max_length >= 2644


def test_the_16_bit_path_keeps_completion_only_loss_and_checkpointing() -> None:
    args = trainer_kwargs(sft_config(GPUProfile.A100), "bf16", Path("out/trainer"))
    assert args["completion_only_loss"] is True and "dataset_text_field" not in args
    assert args["gradient_checkpointing"] is True and args["bf16"] is True
    off = trainer_kwargs(SFTRunConfig(gradient_checkpointing=False), "bf16", Path("o"))
    assert off["gradient_checkpointing"] is False
    assert (
        peft_kwargs(SFTRunConfig(gradient_checkpointing=False))["use_gradient_checkpointing"]
        is False
    )


def test_a_smoke_run_logs_every_step() -> None:
    assert trainer_kwargs(SFTRunConfig(max_steps=3), "fp16", Path("o"))["logging_steps"] == 1
    assert trainer_kwargs(SFTRunConfig(), "fp16", Path("o"))["logging_steps"] == 5


def test_length_report_names_the_longest_and_every_truncated_conversation() -> None:
    report = length_report({"a": 1894, "b": 2597, "c": 2221}, 3072)
    assert (report.conversations, report.longest, report.longest_task) == (3, 2597, "b")
    assert report.truncated == []
    assert length_report({"a": 3073, "b": 3072, "c": 4000}, 3072).truncated == ["a", "c"]


def test_checkpointing_state_counts_the_layers_that_have_it_on() -> None:
    layers = [SimpleNamespace(gradient_checkpointing=on) for on in (True, True, False)]
    assert checkpointing_state([*layers, SimpleNamespace(other=1)]) == (2, 3)
    assert checkpointing_state([SimpleNamespace(gradient_checkpointing=False)] * 4) == (0, 4)


def test_the_memory_guard_stops_only_above_its_limit() -> None:
    assert over_memory_limit(13.01, 13.0) and not over_memory_limit(13.0, 13.0)
    assert not over_memory_limit(14.5, None)


def test_a100_profile_keeps_the_single_card_defaults() -> None:
    assert sft_config(GPUProfile.A100).precision == "auto"
    a100 = grpo_config(GPUProfile.A100, RewardKind.MIX)
    assert (a100.gpu_mode, a100.load_in_4bit, a100.gpu_memory_utilization) == (
        "shared",
        False,
        0.5,
    )


def test_a_saved_adapter_is_pointed_at_this_sessions_base(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "/kaggle/input/old/path", "r": 8}'
    )
    point_adapter_at_base(adapter, "/kaggle/input/new/qwen3-4b-instruct-2507")
    saved = json.loads((adapter / "adapter_config.json").read_text())
    assert saved == {"base_model_name_or_path": "/kaggle/input/new/qwen3-4b-instruct-2507", "r": 8}


def test_the_merged_model_goes_to_its_own_folder_when_one_is_given(tmp_path: Path) -> None:
    assert merged_path(SFTRunConfig(out=tmp_path / "sft")) == tmp_path / "sft" / "merged"
    elsewhere = SFTRunConfig(out=tmp_path / "sft", merged_dir=tmp_path / "tmp-merged")
    assert merged_path(elsewhere) == tmp_path / "tmp-merged"


def test_the_art_model_is_stored_under_the_grpo_run_id() -> None:
    """ART 0.5.23 requires run_name and keeps checkpoints under it (the third smoke's error)."""
    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE)
    assert trainable_model_kwargs(config, "grpo-verifiable") == {
        "name": "bank-verifiable",
        "run_name": "grpo-verifiable",
        "project": "arl-bank",
        "base_model": config.base_model,
    }
    assert trainable_model_kwargs(config, "grpo-verifiable", name="x")["name"] == "x"


def test_an_evaluation_finds_the_runs_checkpoints_and_a_baseline_finds_none() -> None:
    assert eval_run_name("grpo-verifiable", baseline=False) == "grpo-verifiable"
    assert eval_run_name("grpo-verifiable", baseline=True) == "grpo-verifiable-baseline"


def test_every_grpo_step_trains_with_the_clipped_ppo_loss() -> None:
    """ART's own default is CISPO; this project's GRPO is the clipped surrogate, passed every
    time so a change of ART's default cannot change the method."""
    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.MIX)
    assert LOSS_FN == "ppo" and config.loss_fn == "ppo"
    assert train_kwargs(config) == {"learning_rate": config.learning_rate, "loss_fn": "ppo"}


def test_each_step_logs_whether_art_trained_or_skipped_the_update() -> None:
    """ART skips the update when every group had one reward (both of the twelfth smoke's steps);
    the step's log line says so through the trainable-group count."""
    skipped = {"data/step_num_groups_trainable": 0.0, "time/step_backend_train_s": 3.5}
    assert update_fields(skipped) == {
        "trainable_groups": 0.0,
        "train_loss": None,
        "train_seconds": 3.5,
    }
    trained = {"data/step_num_groups_trainable": 2.0, "loss/train": 0.04, "other": 1.0}
    assert update_fields(trained)["trainable_groups"] == 2.0
    assert update_fields(trained)["train_loss"] == 0.04
    assert set(update_fields(None).values()) == {None}


@pytest.mark.parametrize("reward", list(RewardKind))
def test_the_t4_profile_runs_arts_vllm_eagerly_for_every_reward(reward: RewardKind) -> None:
    """The seventh smoke: vLLM's torch.compile path loaded tilelang's CUDA-runtime stub and the
    engine could not start on the T4. Eager mode never builds that backend."""
    engine = internal_config(grpo_config(GPUProfile.KAGGLE_T4, reward))["engine_args"]
    assert engine["enforce_eager"] is True
    assert engine["dtype"] == "half" and engine["max_model_len"] == 4096


def test_the_a100_profile_keeps_vllms_compiled_engine() -> None:
    engine = internal_config(grpo_config(GPUProfile.A100, RewardKind.VERIFIABLE))["engine_args"]
    assert "enforce_eager" not in engine
