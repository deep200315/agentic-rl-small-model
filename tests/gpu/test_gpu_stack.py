"""On the GPU host (after gpu/setup.sh): the trainer APIs the GPU stages call exist.

These are the names that could only be checked against the installed versions there (ART
0.5.23 and the TRL it pins), so a wrong one fails here in seconds instead of mid-run.
"""

import inspect
import os
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_a_cuda_device_is_visible() -> None:
    assert torch.cuda.device_count() >= 1


def test_art_offers_what_the_grpo_stage_uses() -> None:
    art = pytest.importorskip("art")
    from art.local import LocalBackend

    for name in ("TrainableModel", "Trajectory", "TrajectoryGroup", "gather_trajectory_groups"):
        assert hasattr(art, name), name
    assert hasattr(art.dev, "InternalModelConfig")
    assert hasattr(LocalBackend, "train")


def test_trl_sft_config_takes_the_arguments_the_sft_stage_passes() -> None:
    trl = pytest.importorskip("trl")
    parameters = inspect.signature(trl.SFTConfig).parameters
    for name in ("completion_only_loss", "dataset_text_field", "max_length", "max_steps"):
        assert name in parameters, name


def test_art_internal_config_has_the_keys_the_trainer_sets() -> None:
    art = pytest.importorskip("art")
    keys = set(art.dev.InternalModelConfig.__annotations__)
    for key in ("init_args", "engine_args", "trainer_args", "trainer_gpu_ids", "inference_gpu_ids"):
        assert key in keys, key


def test_unsloth_imports_and_the_card_reports_its_bf16_support() -> None:
    pytest.importorskip("unsloth")
    # On a T4 this is False and every stage runs fp16; on an A100 it is True.
    assert isinstance(torch.cuda.is_bf16_supported(), bool)


def test_unsloth_masks_the_loss_to_responses_with_the_arguments_the_sft_stage_passes() -> None:
    pytest.importorskip("unsloth")
    from unsloth.chat_templates import train_on_responses_only

    parameters = inspect.signature(train_on_responses_only).parameters
    assert {"trainer", "instruction_part", "response_part"} <= set(parameters)


@pytest.mark.skipif(
    not os.environ.get("ARL_TEST_BASE_MODEL"), reason="set ARL_TEST_BASE_MODEL to a local model"
)
def test_the_base_models_chat_template_gives_one_trained_span_per_assistant_turn() -> None:
    """The real template, on real SFT records: what the response-only loss would train on."""
    from transformers import AutoTokenizer

    from app.core.env.split import Split, split_tasks
    from app.core.sft.data import scripted_records
    from app.core.train.sft import conversation_texts, response_spans

    tokenizer = AutoTokenizer.from_pretrained(Path(os.environ["ARL_TEST_BASE_MODEL"]))
    records = scripted_records(split_tasks(Split.TRAIN), per_cell=1)[:8]
    tools = [t.model_dump(mode="json") for t in records[0].tools]

    def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return str(
            tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        )

    for record, row in zip(records, conversation_texts(records, render), strict=True):
        spans = response_spans(row["text"])
        assistants = [m for m in record.messages if m.role == "assistant"]
        for span, message in zip(spans, assistants, strict=True):
            assert message.content.strip()[:30] in span
            for call in message.tool_calls or []:
                assert call.function.name in span
        assert not any("<tool_response>" in span for span in spans)
