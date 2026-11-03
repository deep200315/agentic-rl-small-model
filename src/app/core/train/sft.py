"""SFT for format on the GPU host: TRL's SFTTrainer with a PEFT LoRA, then a merged checkpoint.

Each scripted conversation becomes one prompt/completion pair per assistant turn, rendered with
the model's own chat template (tools included), so the loss falls only on what the agent says
or calls. The merged model is the starting point for GRPO. GPU only: torch, transformers, peft,
trl and datasets come from gpu/setup.sh, never from this project's lock file.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.kaavali import Provenance
from app.core.run_files import write_run
from app.core.runlog_io import Recorder
from app.core.train.session import SessionClock
from app.schemas.run import RunKind, RunSummary
from app.schemas.sft import SFTRecord

# render(messages, add_generation_prompt) -> text, e.g. tokenizer.apply_chat_template.
Render = Callable[[list[dict[str, Any]], bool], str]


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
    out: Path = Path("gpu/results/sft")
    epochs: Annotated[float, Field(gt=0)] = 2
    max_steps: int = -1  # > 0 caps the run (the smoke stage)
    learning_rate: Annotated[float, Field(gt=0)] = 1e-4
    lora_r: Annotated[int, Field(gt=0)] = 16
    lora_alpha: Annotated[int, Field(gt=0)] = 32
    max_length: Annotated[int, Field(gt=0)] = 4096
    batch_size: Annotated[int, Field(gt=0)] = 4
    grad_accum: Annotated[int, Field(gt=0)] = 4
    seed: int = 0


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


def load_records(path: Path) -> list[SFTRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SFTRecord.model_validate_json(line) for line in lines if line.strip()]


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
    peft_config: Any = None
    if config.load_in_4bit:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            config.base_model,
            max_seq_length=config.max_length,
            dtype=dtype,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=LORA_TARGETS,
            use_gradient_checkpointing="unsloth",
            random_state=config.seed,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.base_model)
        model = AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype=dtype)
        peft_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        text = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
        )
        return str(text)

    pairs = [p for r in records for p in prompt_completion_pairs(r, render)]
    stopped = False

    class SessionCallback(TrainerCallback):  # type: ignore[misc]
        """Checkpoint on time and stop before the session limit."""

        def __init__(self) -> None:
            self.last = clock.clock()

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            nonlocal stopped
            now = clock.clock()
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
        args=trl.SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=config.epochs,
            max_steps=config.max_steps,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.grad_accum,
            learning_rate=config.learning_rate,
            max_length=config.max_length,
            completion_only_loss=True,
            bf16=precision == "bf16",
            fp16=precision == "fp16",
            logging_steps=5,
            # Saves come from SessionCallback (on time) and the end of training.
            save_strategy="steps",
            save_steps=10**9,
            save_total_limit=2,
            report_to=[],
            seed=config.seed,
        ),
        train_dataset=Dataset.from_list(pairs),
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[SessionCallback()],
    )
    resume = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    result = trainer.train(resume_from_checkpoint=resume)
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
    merged = config.out / "merged"
    if config.load_in_4bit:
        # A 4-bit base cannot take the LoRA in place: Unsloth dequantizes and merges to 16 bit.
        trainer.model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    else:
        trainer.model.save_pretrained(str(config.out / "adapter"))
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
                "pairs": len(pairs),
                "train_loss": float(result.training_loss),
                "merged": str(merged),
                "resumed_from": Path(resume).name if resume else None,
            },
            notes=f"SFT for format on {len(records)} scripted conversations ({len(pairs)} turns).",
        ),
    )
    return merged
