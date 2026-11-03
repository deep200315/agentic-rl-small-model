"""SFT for format on the GPU host: TRL's SFTTrainer with a PEFT LoRA, then a merged checkpoint.

Each scripted conversation becomes one prompt/completion pair per assistant turn, rendered with
the model's own chat template (tools included), so the loss falls only on what the agent says
or calls. The merged model is the starting point for GRPO. GPU only: torch, transformers, peft,
trl and datasets come from gpu/setup.sh, never from this project's lock file.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.env.kaavali import Provenance
from app.core.run_files import write_run
from app.core.runlog_io import Recorder
from app.schemas.run import RunKind, RunSummary
from app.schemas.sft import SFTRecord

# render(messages, add_generation_prompt) -> text, e.g. tokenizer.apply_chat_template.
Render = Callable[[list[dict[str, Any]], bool], str]


class SFTRunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_model: str = "Qwen/Qwen3-4B-Instruct-2507"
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


def train_sft(  # pragma: no cover - needs a GPU
    config: SFTRunConfig, run_id: str, runs_dir: Path, recorder: Recorder | None = None
) -> Path:
    """Train, save the adapter and the merged model, write a run folder. Returns merged dir.

    With a recorder, every entry of the trainer's log history (loss, learning rate, epoch) is a
    `train_log` line in the run log. SFT makes no model calls, so the run has no call records.
    """
    import torch
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    records = load_records(config.data)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    tools = [t.model_dump(mode="json") for t in records[0].tools]

    def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        text = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt
        )
        return str(text)

    pairs = [p for r in records for p in prompt_completion_pairs(r, render)]
    model = AutoModelForCausalLM.from_pretrained(config.base_model, torch_dtype=torch.bfloat16)
    trainer = trl.SFTTrainer(
        model=model,
        args=trl.SFTConfig(
            output_dir=str(config.out / "trainer"),
            num_train_epochs=config.epochs,
            max_steps=config.max_steps,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.grad_accum,
            learning_rate=config.learning_rate,
            max_length=config.max_length,
            completion_only_loss=True,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            seed=config.seed,
        ),
        train_dataset=Dataset.from_list(pairs),
        peft_config=LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        processing_class=tokenizer,
    )
    result = trainer.train()
    if recorder is not None:
        for entry in trainer.state.log_history:
            numbers: dict[str, Any] = {
                str(k): v for k, v in entry.items() if isinstance(v, int | float)
            }
            recorder.run.log("info", "train_log", **numbers)
    trainer.model.save_pretrained(str(config.out / "adapter"))
    merged = config.out / "merged"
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
            trainer=f"TRL {trl.__version__} SFTTrainer + PEFT LoRA",
            config={
                **config.model_dump(mode="json"),
                "records": len(records),
                "pairs": len(pairs),
                "train_loss": float(result.training_loss),
                "merged": str(merged),
            },
            notes=f"SFT for format on {len(records)} scripted conversations ({len(pairs)} turns).",
        ),
    )
    return merged
