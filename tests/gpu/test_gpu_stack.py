"""On the GPU host (after gpu/kaggle/setup.sh or gpu/setup.sh): what the GPU stages call exists,
and the SFT data trains on what it should.

These could only be checked against the versions installed there (ART 0.5.23 and the TRL and
Unsloth it pins), so a wrong name fails here in seconds instead of mid-run. The same file runs in
a Kaggle CPU session (`stage.sh cpucheck`): tests that need CUDA, or a library that refuses to
load without a GPU, skip there and say so. With ARL_TEST_BASE_MODEL (a local model folder), the
chat-template tests run on real SFT records (ARL_TEST_SFT_DATA, else built here).
"""

import importlib
import inspect
import os
import re
import typing
from pathlib import Path
from typing import Any

import pytest

from app.core.train.sft import QWEN_INSTRUCTION_PART, QWEN_RESPONSE_PART
from app.schemas.sft import SFTRecord

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
needs_base_model = pytest.mark.skipif(
    not os.environ.get("ARL_TEST_BASE_MODEL"), reason="set ARL_TEST_BASE_MODEL to a local model"
)


def gpu_library(name: str) -> Any:
    """Import a GPU-stack library. Without a GPU, one that refuses to load skips (Unsloth)."""
    try:
        return importlib.import_module(name)
    except ImportError:
        pytest.skip(f"{name} is not installed here (gpu/kaggle/setup.sh installs it)")
    except Exception as exc:
        if torch.cuda.is_available():
            raise
        pytest.skip(f"{name} does not load without a GPU ({type(exc).__name__})")


@needs_cuda
def test_a_cuda_device_is_visible() -> None:
    assert torch.cuda.device_count() >= 1


def test_art_offers_what_the_grpo_stage_uses() -> None:
    art = gpu_library("art")
    local = gpu_library("art.local")

    for name in ("TrainableModel", "Trajectory", "TrajectoryGroup", "gather_trajectory_groups"):
        assert hasattr(art, name), name
    assert hasattr(art.dev, "InternalModelConfig")
    assert hasattr(local.LocalBackend, "train")


def test_trl_sft_config_takes_the_arguments_the_sft_stage_passes() -> None:
    trl = gpu_library("trl")
    parameters = inspect.signature(trl.SFTConfig).parameters
    for name in ("completion_only_loss", "dataset_text_field", "max_length", "max_steps"):
        assert name in parameters, name


def _loss_options(parameter: inspect.Parameter) -> list[str]:
    annotation = parameter.annotation
    if isinstance(annotation, str):  # postponed annotations: Literal['cispo', 'ppo']
        return re.findall(r"['\"]([^'\"]+)['\"]", annotation)
    return [str(option) for option in typing.get_args(annotation)]


def test_art_trainable_model_takes_the_arguments_the_grpo_and_eval_stages_pass() -> None:
    """A missing required argument fails here, not mid-run (ART 0.5.23 added run_name)."""
    art = gpu_library("art")
    from app.core.train.art_grpo import ArtGRPOConfig, trainable_model_kwargs
    from app.schemas.reward import RewardKind

    config = ArtGRPOConfig(reward=RewardKind.VERIFIABLE)
    signature = inspect.signature(art.TrainableModel.__init__)
    for run_name in ("grpo-verifiable", "grpo-verifiable-baseline"):
        kwargs = trainable_model_kwargs(config, run_name)
        signature.bind(None, **kwargs, _internal_config=None)  # TypeError if one is missing


def test_art_train_takes_the_ppo_loss_and_our_arguments() -> None:
    local = gpu_library("art.local")
    from app.core.train.art_grpo import LOSS_FN, ArtGRPOConfig, train_kwargs
    from app.schemas.reward import RewardKind

    signature = inspect.signature(local.LocalBackend.train)
    signature.bind(None, None, [], **train_kwargs(ArtGRPOConfig(reward=RewardKind.JUDGE)))
    loss_fn = signature.parameters["loss_fn"]
    assert LOSS_FN in _loss_options(loss_fn), _loss_options(loss_fn)
    # ART 0.5.23's default is CISPO. The stages pass "ppo" every time, so a new default cannot
    # change the method; if this fails, ART changed it: update the README and EVALS notes.
    assert loss_fn.default == "cispo", loss_fn.default


def test_arts_own_server_environment_keeps_the_aliased_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ART's real `_vllm_runtime_subprocess_env` drops /nvidia/ paths (the fourth smoke); with
    the aliases the driver stays reachable. Runs on a CPU host too: no GPU is touched."""
    runtime = gpu_library("art.vllm_runtime")
    from app.core.train.art_env import prepare_art_server_env
    from app.core.train.art_preflight import driver_reachable

    driver = tmp_path / "usr" / "local" / "nvidia" / "lib64"
    driver.mkdir(parents=True)
    (driver / "libcuda.so.1").write_text("")
    server = tmp_path / "runtime" / ".venv" / "bin" / runtime.RUNTIME_SERVER
    server.parent.mkdir(parents=True)
    server.write_text("")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{driver}{os.pathsep}/usr/local/cuda/lib64")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    before = runtime._vllm_runtime_subprocess_env([str(server)])["LD_LIBRARY_PATH"]
    assert not driver_reachable(before)  # ART dropped it
    prepare_art_server_env(alias_root=tmp_path / "aliases")  # sets os.environ, as train_grpo does
    after = runtime._vllm_runtime_subprocess_env([str(server)])
    assert driver_reachable(after["LD_LIBRARY_PATH"])
    assert after["VLLM_USE_V2_MODEL_RUNNER"] == "0"  # vLLM's V1 runner (the eighth smoke)


def test_the_checks_server_log_path_is_where_art_writes_it(tmp_path: Path) -> None:
    """ART's own model folder for the check (art/utils/output_dirs.py) plus logs/
    vllm-runtime.log is the file `art-runtime-check` reports. Needs no GPU."""
    art = gpu_library("art")
    from art.utils.output_dirs import get_model_dir

    from app.core.train.art_grpo import ArtGRPOConfig, trainable_model_kwargs
    from app.core.train.art_preflight import RUN_NAME, server_log_path
    from app.schemas.reward import RewardKind

    config = ArtGRPOConfig(reward=RewardKind.VERIFIABLE)
    model = art.TrainableModel(**trainable_model_kwargs(config, RUN_NAME))
    model_dir = Path(get_model_dir(model=model, art_path=str(tmp_path / "art")))
    assert model_dir / "logs" / "vllm-runtime.log" == server_log_path(tmp_path, config.project)


def test_art_internal_config_has_the_keys_the_trainer_sets() -> None:
    art = gpu_library("art")
    keys = set(art.dev.InternalModelConfig.__annotations__)
    for key in ("init_args", "engine_args", "trainer_args", "trainer_gpu_ids", "inference_gpu_ids"):
        assert key in keys, key


@needs_cuda
def test_unsloth_imports_and_the_card_reports_its_bf16_support() -> None:
    gpu_library("unsloth")
    # On a T4 this is False and every stage runs fp16; on an A100 it is True.
    assert isinstance(torch.cuda.is_bf16_supported(), bool)


@needs_cuda
def test_unsloth_masks_the_loss_to_responses_with_the_arguments_the_sft_stage_passes() -> None:
    chat_templates = gpu_library("unsloth.chat_templates")
    parameters = inspect.signature(chat_templates.train_on_responses_only).parameters
    assert {"trainer", "instruction_part", "response_part"} <= set(parameters)


def _records(limit: int | None = 8) -> list[SFTRecord]:
    from app.core.env.split import Split, split_tasks
    from app.core.sft.data import scripted_records
    from app.core.train.sft import load_records

    data = os.environ.get("ARL_TEST_SFT_DATA")
    records = load_records(Path(data)) if data else scripted_records(split_tasks(Split.TRAIN), 2)
    return records[:limit]


def _tokenizer_and_texts(limit: int | None = 8) -> tuple[Any, list[SFTRecord], list[str]]:
    from transformers import AutoTokenizer

    from app.core.train.sft import conversation_texts

    tokenizer = AutoTokenizer.from_pretrained(Path(os.environ["ARL_TEST_BASE_MODEL"]))
    records = _records(limit)
    tools = [t.model_dump(mode="json") for t in records[0].tools]

    def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return str(
            tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        )

    return tokenizer, records, [row["text"] for row in conversation_texts(records, render)]


def _occurrences(ids: list[int], part: list[int]) -> int:
    return sum(ids[i : i + len(part)] == part for i in range(len(ids) - len(part) + 1))


@needs_base_model
def test_the_base_models_chat_template_gives_one_trained_span_per_assistant_turn() -> None:
    """The real template, on real SFT records: what the response-only loss would train on."""
    from app.core.train.sft import response_spans

    _, records, texts = _tokenizer_and_texts()
    for record, text in zip(records, texts, strict=True):
        spans = response_spans(text)
        assistants = [m for m in record.messages if m.role == "assistant"]
        for span, message in zip(spans, assistants, strict=True):
            assert message.content.strip()[:30] in span
            for call in message.tool_calls or []:
                assert call.function.name in span
        assert not any("<tool_response>" in span for span in spans)


@needs_base_model
def test_every_sft_conversation_fits_the_kaggle_cap_untruncated() -> None:
    from app.core.train.profiles import GPUProfile, sft_config
    from app.core.train.sft import length_report

    tokenizer, records, texts = _tokenizer_and_texts(limit=None)
    lengths = {
        r.task_id: len(tokenizer(t, add_special_tokens=False)["input_ids"])
        for r, t in zip(records, texts, strict=True)
    }
    report = length_report(lengths, sft_config(GPUProfile.KAGGLE_T4).max_length)
    print(f"SFT conversations: {report.conversations}, longest {report.longest} tokens")
    assert report.truncated == []


@needs_base_model
def test_the_turn_headers_tokenize_the_same_inside_every_conversation() -> None:
    """Unsloth finds turns by token ids, not text: each header must keep its ids in context."""
    tokenizer, records, texts = _tokenizer_and_texts()
    response = tokenizer(QWEN_RESPONSE_PART, add_special_tokens=False)["input_ids"]
    instruction = tokenizer(QWEN_INSTRUCTION_PART, add_special_tokens=False)["input_ids"]
    for record, text in zip(records, texts, strict=True):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assistants = sum(m.role == "assistant" for m in record.messages)
        assert _occurrences(ids, response) == assistants, record.task_id
        assert _occurrences(ids, instruction) >= 1, record.task_id


def _unsloth_masking() -> Any:
    """unsloth_zoo's `train_on_responses_only`. Without a GPU, unsloth_zoo's package init refuses
    to load (NotImplementedError), so its `dataset_utils` module is loaded under a bare package
    instead: the same masking code, without the device check."""
    try:
        from unsloth_zoo.dataset_utils import train_on_responses_only

        return train_on_responses_only
    except Exception as exc:
        if torch.cuda.is_available():
            raise
        refused = f"{type(exc).__name__}: {exc}"
    import importlib.util
    import sys
    import types

    spec = importlib.util.find_spec("unsloth_zoo")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("unsloth_zoo is not installed here")
    for name in [m for m in sys.modules if m == "unsloth_zoo" or m.startswith("unsloth_zoo.")]:
        del sys.modules[name]
    package = types.ModuleType("unsloth_zoo")
    package.__path__ = list(spec.submodule_search_locations)
    sys.modules["unsloth_zoo"] = package
    try:
        module = importlib.import_module("unsloth_zoo.dataset_utils")
    except Exception as exc:
        pytest.skip(f"unsloth_zoo needs a GPU ({refused}); dataset_utils alone: {exc!r}")
    return module.train_on_responses_only


@needs_base_model
def test_unsloths_response_only_masking_trains_exactly_the_assistant_turns() -> None:
    """Unsloth's own masking function on a tiny batch, against the spans worked out from text."""
    from app.core.train.sft import response_spans

    train_on_responses_only = _unsloth_masking()
    if "return_function" not in inspect.signature(train_on_responses_only).parameters:
        pytest.skip("this unsloth_zoo has no return_function: checked with a trainer on the GPU")

    tokenizer, _, texts = _tokenizer_and_texts()
    mask = train_on_responses_only(
        None,
        instruction_part=QWEN_INSTRUCTION_PART,
        response_part=QWEN_RESPONSE_PART,
        tokenizer=tokenizer,
        return_function=True,
    )
    batch = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts[:4]]
    labels = mask({"input_ids": batch})["labels"]
    for text, ids, row in zip(texts, batch, labels, strict=False):
        trained = tokenizer.decode([i for i, label in zip(ids, row, strict=True) if label != -100])
        expected = "".join(response_spans(text))
        assert "".join(trained.split()) == "".join(expected.split())
