"""SFT for format on the GPU host: TRL's SFTTrainer with a LoRA, then a merged checkpoint.

The scripted conversations are rendered with the model's own chat template (tools included),
and the loss falls only on what the agent says or calls:
- on a 16-bit base (plain TRL), as one prompt/completion pair per assistant turn;
- on Unsloth's 4-bit base (Kaggle's T4), as one text per conversation, masked to the assistant
  turns by Unsloth's `train_on_responses_only`. Unsloth's SFTTrainer does not take
  prompt/completion data (it asks for a `formatting_func`; the first Kaggle smoke failed there).
The merged model is the starting point for GRPO. GPU only: torch, transformers, peft, trl,
datasets and unsloth come from the GPU setup, never from this project's lock file.
"""

import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.kaavali import Provenance
from app.core.run_files import write_run
from app.core.runlog_io import Recorder, log_event
from app.core.train.session import SessionClock
from app.schemas.run import RunKind, RunSummary
from app.schemas.sft import SFTRecord

# render(messages, add_generation_prompt) -> text, e.g. tokenizer.apply_chat_template.
Render = Callable[[list[dict[str, Any]], bool], str]


# What `train_on_responses_only` trains on in Qwen's chat template: from each assistant header to
# the next user header. Tool results are user turns there, so they are masked like the customer.
QWEN_INSTRUCTION_PART = "<|im_start|>user\n"
QWEN_RESPONSE_PART = "<|im_start|>assistant\n"

Precision = Literal["auto", "bf16", "fp16"]
# The linear layers Unsloth's get_peft_model wraps for Qwen-style models.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def resolve_precision(requested: Precision, bf16_supported: bool) -> Literal["bf16", "fp16"]:
    """ "auto" picks bf16 where the GPU has it (A100, H100) and fp16 elsewhere (T4)."""
    if requested == "auto":
        return "bf16" if bf16_supported else "fp16"
    if requested == "bf16" and not bf16_supported:
        raise ValueError("this GPU has no bf16 (a T4 is fp16 only): use precision fp16 or auto")
    return requested


class SFTRunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    precision: Precision = "auto"
    # Unsloth 4-bit base with a LoRA on top (QLoRA-style), for 16 GB cards such as Kaggle's T4.
    load_in_4bit: bool = False
    data: Path = Path(".arl/sft/train.jsonl")
    out: Path = Path("gpu/results/sft")  # checkpoints (out/trainer) and the adapter (out/adapter)
    # Where the merged 16-bit model goes (default out/merged). Kaggle keeps it in /tmp and
    # rebuilds it each session from the small adapter, so the saved output stays small.
    merged_dir: Path | None = None
    epochs: Annotated[float, Field(gt=0)] = 2
    max_steps: int = -1  # > 0 caps the run (the smoke stage)
    learning_rate: Annotated[float, Field(gt=0)] = 1e-4
    lora_r: Annotated[int, Field(gt=0)] = 16
    lora_alpha: Annotated[int, Field(gt=0)] = 32
    max_length: Annotated[int, Field(gt=0)] = 4096  # no conversation may be longer: never truncated
    batch_size: Annotated[int, Field(gt=0)] = 4
    grad_accum: Annotated[int, Field(gt=0)] = 4
    # Recompute activations in the backward pass instead of keeping every layer's. It must be
    # on in the trainer's own arguments: see `trainer_kwargs`.
    gradient_checkpointing: bool = True
    # Stop cleanly after the first step if the GPU's peak reserved memory is above this (GiB).
    memory_limit_gib: Annotated[float, Field(gt=0)] | None = None
    seed: int = 0


class SFTStopped(RuntimeError):
    """SFT stopped on purpose before or after its first step; the message says why."""


class LengthReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    conversations: int
    longest: int  # tokens
    longest_task: str
    max_length: int
    truncated: list[str]  # task ids longer than max_length


def prompt_completion_pairs(record: SFTRecord, render: Render) -> list[dict[str, str]]:
    """One pair per assistant message: the rendered history, then that message alone."""
    messages = [m.model_dump(mode="json", exclude_none=True) for m in record.messages]
    pairs: list[dict[str, str]] = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = render(messages[:i], True)
        full = render(messages[: i + 1], False)
        if not full.startswith(prompt):
            raise ValueError(f"{record.task_id}: chat template rewrites earlier turns")
        pairs.append({"prompt": prompt, "completion": full[len(prompt) :]})
    return pairs


def response_spans(
    text: str,
    instruction_part: str = QWEN_INSTRUCTION_PART,
    response_part: str = QWEN_RESPONSE_PART,
) -> list[str]:
    """The parts of a rendered conversation a response-only loss trains on: from each
    `response_part` to the next `instruction_part`, or to the end."""
    return [chunk.split(instruction_part, 1)[0] for chunk in text.split(response_part)[1:]]


def conversation_texts(records: list[SFTRecord], render: Render) -> list[dict[str, str]]:
    """One rendered text per conversation, for the 4-bit (Unsloth) path.

    Each must have exactly one trained span per assistant message, so a chat template that
    marks turns differently fails here, before the model loads, not as a silent loss on the
    whole conversation.
    """
    rows = []
    for record in records:
        messages = [m.model_dump(mode="json", exclude_none=True) for m in record.messages]
        text = render(messages, False)
        assistants = sum(m["role"] == "assistant" for m in messages)
        spans = response_spans(text)
        if len(spans) != assistants:
            raise ValueError(
                f"{record.task_id}: {len(spans)} spans after {QWEN_RESPONSE_PART!r} for "
                f"{assistants} assistant messages; the response-only loss would be wrong"
            )
        rows.append({"text": text})
    return rows


def length_report(lengths: dict[str, int], max_length: int) -> LengthReport:
    """Token lengths of the rendered conversations (task id -> tokens) against the cap."""
    longest_task = max(lengths, key=lengths.__getitem__)
    return LengthReport(
        conversations=len(lengths),
        longest=lengths[longest_task],
        longest_task=longest_task,
        max_length=max_length,
        truncated=sorted(task for task, n in lengths.items() if n > max_length),
    )


def unsloth_load_kwargs(config: SFTRunConfig) -> dict[str, Any]:
    """`FastLanguageModel.from_pretrained` arguments (the dtype is added on the GPU)."""
    return {"max_seq_length": config.max_length, "load_in_4bit": config.load_in_4bit}


def peft_kwargs(config: SFTRunConfig) -> dict[str, Any]:
    """`FastLanguageModel.get_peft_model` arguments."""
    return {
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "target_modules": LORA_TARGETS,
        "use_gradient_checkpointing": "unsloth" if config.gradient_checkpointing else False,
        "random_state": config.seed,
    }


def trainer_kwargs(
    config: SFTRunConfig, precision: Literal["bf16", "fp16"], output_dir: Path
) -> dict[str, Any]:
    """`trl.SFTConfig` arguments.

    `gradient_checkpointing` must be set here, not only in `get_peft_model`: Unsloth's SFTTrainer
    calls `model.for_training(use_gradient_checkpointing=args.gradient_checkpointing)` when it
    is built and again when `train()` starts, and that writes the flag onto every layer. The
    default is False (TrainingArguments; TRL's SFTConfig keeps it), which switched it off in the
    second Kaggle smoke: every layer's activations stayed in memory and the first step ran out.
    """
    data: dict[str, Any] = (
        {"dataset_text_field": "text"} if config.load_in_4bit else {"completion_only_loss": True}
    )
    return {
        "output_dir": str(output_dir),
        "num_train_epochs": config.epochs,
        "max_steps": config.max_steps,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.grad_accum,
        "gradient_checkpointing": config.gradient_checkpointing,
        "learning_rate": config.learning_rate,
        "max_length": config.max_length,
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "logging_steps": 1 if 0 < config.max_steps <= 10 else 5,
        # Saves come from SessionCallback (on time) and the end of training.
        "save_strategy": "steps",
        "save_steps": 10**9,
        "save_total_limit": 2,
        "report_to": [],
        "seed": config.seed,
        **data,
    }


def checkpointing_state(modules: Iterable[Any]) -> tuple[int, int]:
    """(modules with gradient checkpointing on, modules that have the flag)."""
    flags = [m.gradient_checkpointing for m in modules if hasattr(m, "gradient_checkpointing")]
    return sum(bool(f) for f in flags), len(flags)


def over_memory_limit(peak_gib: float, limit_gib: float | None) -> bool:
    return limit_gib is not None and peak_gib > limit_gib


def load_records(path: Path) -> list[SFTRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SFTRecord.model_validate_json(line) for line in lines if line.strip()]


def merged_path(config: SFTRunConfig) -> Path:
    return config.merged_dir or config.out / "merged"


def point_adapter_at_base(adapter_dir: Path, base_model: str) -> None:
    """Make a saved LoRA adapter name this session's copy of its base model.

    The adapter records the base path it was trained on; on Kaggle that path can differ between
    sessions, so a merge in a later session points it at the base it is given.
    """
    config_file = adapter_dir / "adapter_config.json"
    adapter = json.loads(config_file.read_text(encoding="utf-8"))
    adapter["base_model_name_or_path"] = base_model
    config_file.write_text(json.dumps(adapter, indent=2) + "\n", encoding="utf-8")


def merge_adapter(  # pragma: no cover - needs a GPU
    base_model: str, adapter_dir: Path, out: Path, *, load_in_4bit: bool, max_length: int
) -> Path:
    """Merge a saved LoRA adapter into its base and save a 16-bit model at `out`."""
    point_adapter_at_base(adapter_dir, base_model)
    if load_in_4bit:
        from unsloth import FastLanguageModel

        # Unsloth merges into the 16-bit weights of the base (a 4-bit base cannot take it).
        model, tokenizer = FastLanguageModel.from_pretrained(
            str(adapter_dir), max_seq_length=max_length, load_in_4bit=True
        )
        model.save_pretrained_merged(str(out), tokenizer, save_method="merged_16bit")
    else:
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer

        model = AutoPeftModelForCausalLM.from_pretrained(str(adapter_dir), torch_dtype="auto")
        model.merge_and_unload().save_pretrained(str(out))
        AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(str(out))
    return out


def step_control(clock: SessionClock, step_seconds: float) -> tuple[bool, bool]:
    """After a training step: (save a checkpoint now, stop for the session limit)."""
    clock.record_step(step_seconds)
    if clock.should_stop():
        return True, True
    return clock.checkpoint_due(), False


def train_sft(  # pragma: no cover - needs a GPU
    config: SFTRunConfig,
    run_id: str,
    runs_dir: Path,
    clock: SessionClock,
    recorder: Recorder | None = None,
) -> Path | None:
    """Train, save the adapter and the merged model, write a run folder. Returns the merged dir,
    or None when it stopped for the session limit (run the same command again to resume).

    Checkpoints go to `<out>/trainer/` at least every `clock.checkpoint_every_s`, and a new
    session resumes from the newest one. With a recorder, every entry of the trainer's log
    history is a `train_log` line in the run log; SFT makes no model calls.
    """
    if config.load_in_4bit:
        import unsloth  # noqa: F401  (Unsloth patches transformers and TRL when imported first)
    import torch
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    precision = resolve_precision(config.precision, torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    records = load_records(config.data)
    tools = [t.model_dump(mode="json") for t in records[0].tools]

    def renderer(tokenizer: Any) -> Render:
        def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
            text = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
            )
            return str(text)

        return render

    def report(
        event: str, level: Literal["info", "warning", "error"] = "info", **fields: Any
    ) -> None:
        print(json.dumps({"event": event, **fields}), flush=True)
        if recorder is not None:
            log_event(recorder, level, event, fields)

    # The data first, with the tokenizer alone: a format problem or a conversation longer than
    # the cap fails in seconds, before the weights load.
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    render = renderer(tokenizer)
    texts = {
        r.task_id: render([m.model_dump(mode="json", exclude_none=True) for m in r.messages], False)
        for r in records
    }
    lengths = length_report(
        {
            task: len(tokenizer(t, add_special_tokens=False)["input_ids"])
            for task, t in texts.items()
        },
        config.max_length,
    )
    report(
        "sft_lengths", **lengths.model_dump(exclude={"truncated"}), truncated=len(lengths.truncated)
    )
    if lengths.truncated:
        raise SFTStopped(
            f"{len(lengths.truncated)} conversations are longer than max_length "
            f"{config.max_length} and would lose their last turns: {lengths.truncated[:5]}"
        )
    if config.load_in_4bit:
        rows = conversation_texts(records, render)
    else:
        rows = [p for r in records for p in prompt_completion_pairs(r, render)]
    peft_config: Any = None
    if config.load_in_4bit:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            config.base_model, dtype=dtype, **unsloth_load_kwargs(config)
        )
        model = FastLanguageModel.get_peft_model(model, **peft_kwargs(config))
    else:
        model = AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype=dtype)
        peft_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    stopped = False
    memory_stop: float | None = None  # the peak (GiB) that stopped training after step 1

    class SessionCallback(TrainerCallback):  # type: ignore[misc]
        """Check checkpointing before step 1 and memory after it; checkpoint on time; stop
        before the session limit."""

        def __init__(self) -> None:
            self.last = clock.clock()

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            model = kwargs.get("model")
            on, flagged = checkpointing_state(model.modules()) if model is not None else (0, 0)
            report(
                "sft_checkpointing",
                requested=config.gradient_checkpointing,
                trainer_flag=bool(args.gradient_checkpointing),
                modules_on=on,
                modules_with_flag=flagged,
            )
            if config.gradient_checkpointing and on == 0:
                raise SFTStopped(
                    "gradient checkpointing was requested but no layer has it on: step 1 would "
                    "keep every layer's activations (the second Kaggle smoke ran out of memory)"
                )
            torch.cuda.reset_peak_memory_stats()
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            nonlocal stopped, memory_stop
            now = clock.clock()
            if state.global_step == 1:
                peak = torch.cuda.max_memory_reserved() / 2**30
                report(
                    "sft_step1_memory",
                    peak_reserved_gib=round(peak, 2),
                    peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    limit_gib=config.memory_limit_gib,
                    longest_tokens=lengths.longest,
                    micro_batches=args.gradient_accumulation_steps,
                    step_seconds=round(now - self.last, 1),
                )
                if over_memory_limit(peak, config.memory_limit_gib):
                    memory_stop = peak
                    control.should_training_stop = True
                    return control
            save, stop = step_control(clock, now - self.last)
            self.last = now
            control.should_save = control.should_save or save
            if stop:
                stopped = True
                control.should_training_stop = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            clock.mark_saved()
            return control

    output_dir = config.out / "trainer"
    trainer = trl.SFTTrainer(
        model=model,
        args=trl.SFTConfig(**trainer_kwargs(config, precision, output_dir)),
        train_dataset=Dataset.from_list(rows),
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[SessionCallback()],
    )
    if config.load_in_4bit:
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer, instruction_part=QWEN_INSTRUCTION_PART, response_part=QWEN_RESPONSE_PART
        )
    resume = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    result = trainer.train(resume_from_checkpoint=resume)
    if memory_stop is not None:
        report("sft_memory_limit", "error", peak_reserved_gib=round(memory_stop, 2))
        raise SFTStopped(
            f"step 1 peaked at {memory_stop:.2f} GiB reserved, above the "
            f"{config.memory_limit_gib} GiB limit: stopped before the T4 runs out"
        )
    if recorder is not None:
        for entry in trainer.state.log_history:
            numbers: dict[str, Any] = {
                str(k): v for k, v in entry.items() if isinstance(v, int | float)
            }
            recorder.run.log("info", "train_log", **numbers)
        if resume:
            recorder.run.log("info", "resumed", checkpoint=Path(resume).name)
    if stopped:  # the callback saved a checkpoint at the stop; the next session resumes it
        if recorder is not None:
            recorder.run.log("warning", "session_limit", step=int(trainer.state.global_step))
        return None
    adapter = config.out / "adapter"
    trainer.model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    merged = merged_path(config)
    if config.load_in_4bit:
        # A 4-bit base cannot take the LoRA in place: Unsloth merges into the 16-bit weights.
        trainer.model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    else:
        trainer.model.merge_and_unload().save_pretrained(str(merged))
        tokenizer.save_pretrained(str(merged))
    write_run(
        runs_dir / run_id,
        RunSummary(
            id=run_id,
            kind=RunKind.SFT,
            provenance=Provenance.REAL,
            created_at=datetime.now(UTC),
            model=config.base_model,
            trainer=f"TRL {trl.__version__} SFTTrainer + LoRA"
            + (" on an Unsloth 4-bit base" if config.load_in_4bit else ""),
            config={
                **config.model_dump(mode="json"),
                "precision_used": precision,
                "records": len(records),
                "samples": len(rows),  # conversations (4-bit) or prompt/completion pairs
                "longest_tokens": lengths.longest,
                "train_loss": float(result.training_loss),
                "merged": str(merged),
                "resumed_from": Path(resume).name if resume else None,
            },
            notes=f"SFT for format on {len(records)} scripted conversations ({len(rows)} samples).",
        ),
    )
    return merged
