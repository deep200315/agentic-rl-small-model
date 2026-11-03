"""Evaluate a trained (or baseline) model through ART's own inference server, on the GPU host.

ART serves the newest LoRA checkpoint of a run over an OpenAI-compatible endpoint, so the
evaluation needs no separate vLLM install (Kaggle's T4s cannot take the CUDA 13 serving pin).
Calls go through the budgeted client, like every other real call, so they are ledgered and
recorded. `baseline=True` registers a fresh model name on the same base: no checkpoint, so
the untrained adapter, i.e. the SFT-only model.
"""

import asyncio
from pathlib import Path

from app.config import Settings
from app.core.env.kaavali import Endpoint, OpenAICompatAgent, Task
from app.core.eval.client import chat_client
from app.core.eval.metrics import evaluate
from app.core.runlog_io import Recorder
from app.core.train.art_grpo import ArtGRPOConfig, internal_config
from app.schemas.episode import Episode

# Every number from a 4-bit model says so (Kaggle runs train and serve a 4-bit base).
BITS = {True: ", 4-bit", False: ""}


async def evaluate_checkpoint(  # pragma: no cover - needs a GPU and ART
    config: ArtGRPOConfig,
    run_folder: Path,
    tasks: list[Task],
    *,
    trials: int,
    settings: Settings,
    recorder: Recorder | None,
    baseline: bool = False,
) -> tuple[list[Episode], float, str, int]:
    """(episodes, wall seconds, model label, checkpoint step) on the given tasks."""
    import art
    from art.local import LocalBackend

    name = f"{config.model_name}-baseline" if baseline else config.model_name
    backend = LocalBackend(path=str(run_folder / "art"))
    model = art.TrainableModel(
        name=name,
        project=config.project,
        base_model=config.base_model,
        _internal_config=art.dev.InternalModelConfig(**internal_config(config)),
    )
    await model.register(backend)
    step = await model.get_step()
    server = model.openai_client()
    endpoint = Endpoint(
        base_url=str(server.base_url), model=model.get_inference_name(), api_key=server.api_key
    )
    label = f"{name} (step {step}{BITS[config.load_in_4bit]})"
    agent = OpenAICompatAgent(chat_client(endpoint, settings, recorder, "art-vllm"), label)
    episodes, wall = await asyncio.to_thread(
        evaluate, tasks, lambda t, k: agent, trials=trials, recorder=recorder, arm=label
    )
    return episodes, wall, label, step
