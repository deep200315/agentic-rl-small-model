"""Evaluate a trained (or baseline) model through ART's own inference server, on the GPU host.

ART serves the newest LoRA checkpoint of a run over an OpenAI-compatible endpoint, so the
evaluation needs no separate vLLM install (Kaggle's T4s cannot take the CUDA 13 serving pin).
Calls go through the budgeted client, like every other real call, so they are ledgered and
recorded. The model is registered under the GRPO run's own ART run name, so ART serves that
run's newest checkpoint; `baseline=True` registers `<run>-baseline` on the same base instead: no
checkpoint, so the untrained adapter, i.e. the SFT-only model.
"""

import asyncio
from pathlib import Path

from app.config import Settings
from app.core.env.kaavali import Endpoint, OpenAICompatAgent, Task
from app.core.eval.client import chat_client
from app.core.eval.metrics import evaluate
from app.core.runlog_io import Recorder, log_event
from app.core.train.art_env import prepare_art_server_env
from app.core.train.art_grpo import (
    ArtGRPOConfig,
    art_path,
    close_backend,
    eval_run_name,
    internal_config,
    trainable_model_kwargs,
)
from app.schemas.episode import Episode

# Every number from a 4-bit model says so (Kaggle runs train and serve a 4-bit base).
BITS = {True: ", 4-bit", False: ""}
# Episodes at once on ART's server. One at a time, the fourteenth smoke's eval took about 75 s an
# episode (vLLM generated about 10 tokens/s for one request on the T4), so 240 episodes would
# take about 5 h. Its KV cache held 23,904 tokens: about 11 conversations of 2k tokens, so 8
# leaves headroom. The episodes and every number computed from them are the same in any order.
EVAL_CONCURRENCY = 8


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
    drivers = prepare_art_server_env()  # before ART starts its server; see art_env.py
    import art
    from art.local import LocalBackend

    if recorder is not None:
        log_event(recorder, "info", "art_driver_env", drivers.model_dump())

    name = f"{config.model_name}-baseline" if baseline else config.model_name
    backend = LocalBackend(path=art_path(run_folder / "art"))
    try:
        run_name = eval_run_name(run_folder.name, baseline=baseline)
        model = art.TrainableModel(
            **trainable_model_kwargs(config, run_name, name=name),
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
            evaluate,
            tasks,
            lambda t, k: agent,
            trials=trials,
            recorder=recorder,
            arm=label,
            concurrency=EVAL_CONCURRENCY,
        )
        return episodes, wall, label, step
    finally:
        await close_backend(backend)
