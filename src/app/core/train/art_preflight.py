"""Fail fast: start ART's vLLM rollout server exactly as GRPO does, before anything is trained.

The fourth Kaggle smoke spent 12 minutes on setup and SFT before ART's rollout server failed
to see its GPU. This check runs first in the stages. It:
1. applies the driver aliases (art_env.py), as `train_grpo` does;
2. computes the environment ART will hand its server (ART's own `_vllm_runtime_subprocess_env`)
   and stops at once if no driver library is reachable from it;
3. registers a model with ART the way `train_grpo` does: the same profile, so the same GPU
   split and CUDA_VISIBLE_DEVICES, and the same internal config. That starts the server;
4. asks the server for a few tokens through ART's own client, as a rollout does, and checks
   the reply carries the token ids ART trains on (the eleventh smoke's rollouts lacked them);
5. closes the backend, which stops the server.
A failure costs the model load and nothing else. ART writes the server's stdout and stderr,
vLLM's engine included, to `<model dir>/logs/vllm-runtime.log` (art/vllm_runtime.py:389-405);
the working folder is inside the stage's saved output, and on a failure the end of that log is
also reported, so the reason always comes back (the fifth smoke's stayed in /tmp).
"""

import asyncio
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.core.train.art_agent import has_token_ids
from app.core.train.art_env import (
    ART_SERVER_ENV,
    DRIVER_LIBS,
    DriverAliases,
    prepare_art_server_env,
)
from app.core.train.art_grpo import (
    ArtGRPOConfig,
    art_path,
    close_backend,
    internal_config,
    trainable_model_kwargs,
)

RUN_NAME = "preflight"
PROMPT = "Reply with the single word: ready."
# ART waits up to 20 min for its server by default (ART_DEDICATED_VLLM_TIMEOUT); a check that
# should take two minutes gives up sooner.
SERVER_TIMEOUT_S = 600
LOG_TAIL_LINES = 80


# Run by ART's runtime interpreter with ART's server environment: ART's vLLM plugin as vLLM loads
# it (on CUDA it loads tilelang and its libcudart stub), then every import path known to reach
# flashinfer.comm: the kernel warm-up (ninth smoke) and the compile backend (seventh). Prints
# the library flashinfer's CUDA-runtime handle is bound to.
IMPORT_PROBE = """
import json, os, sys
import art_vllm_runtime.patches as patches
patches.apply_vllm_runtime_patches()
import flashinfer.comm.cuda_ipc as ipc
import vllm.model_executor.warmup.kernel_warmup
import vllm.model_executor.warmup.minimax_m3_msa_warmup
import vllm.compilation.backends
bound = getattr(getattr(ipc.cudart, "lib", None), "_name", "") or ""
print(json.dumps({"cudart": bound, "tilelang_loaded": "tilelang" in sys.modules,
                  "hook_loaded": "arl_cudart_first" in sys.modules}))
"""
PROBE_TIMEOUT_S = 300


class ImportProbe(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    seconds: float
    cudart: str | None = None  # the library flashinfer's handle is bound to
    tilelang_loaded: bool | None = None
    hook_loaded: bool | None = None
    error: str | None = None


def probe_verdict(returncode: int, stdout: str, stderr: str, seconds: float) -> ImportProbe:
    """The probe's result: it must exit 0, print its JSON line, and not be bound to a stub."""
    lines = [line for line in stdout.splitlines() if line.startswith("{")]
    if returncode != 0 or not lines:
        tail = " | ".join(stderr.strip().splitlines()[-3:]) or f"exit {returncode}, no result"
        return ImportProbe(ok=False, seconds=seconds, error=tail)
    found = json.loads(lines[-1])
    cudart = str(found.get("cudart") or "")
    stub = "stub" in os.path.basename(cudart)
    return ImportProbe(
        ok=bool(cudart) and not stub,
        seconds=seconds,
        cudart=cudart,
        tilelang_loaded=found.get("tilelang_loaded"),
        hook_loaded=found.get("hook_loaded"),
        error=None if cudart and not stub else f"flashinfer's CUDA-runtime handle is {cudart!r}",
    )


def run_import_probe(python: Path, env: dict[str, str]) -> ImportProbe:
    """IMPORT_PROBE in ART's runtime interpreter: seconds, before any model loads."""
    started = time.monotonic()
    try:
        done = subprocess.run(
            [str(python), "-c", IMPORT_PROBE],
            env=env,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return ImportProbe(ok=False, seconds=PROBE_TIMEOUT_S, error="the import probe timed out")
    seconds = round(time.monotonic() - started, 1)
    return probe_verdict(done.returncode, done.stdout, done.stderr, seconds)


class RuntimeCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    reward: str
    gpu_mode: str
    inference_gpus: str  # CUDA_VISIBLE_DEVICES ART gives the server
    drivers: DriverAliases
    art_ld_library_path: str | None  # what ART hands its server (None: not computed)
    server_env: dict[str, str | None] = {}  # ART_SERVER_ENV as ART hands it to its server
    import_probe: ImportProbe | None = None
    driver_reachable: bool | None
    libcuda_in_ldconfig: bool
    ready_seconds: float | None = None
    reply: str | None = None
    completion_tokens: int | None = None
    token_ids: bool | None = None  # the reply carries prompt_token_ids and token_ids
    error: str | None = None
    server_log: str  # ART's vLLM server log (stdout and stderr), inside the saved output
    server_log_tail: list[str] = []  # its last lines, on a failure


def check_workdir(workdir: Path | None, out: Path | None) -> Path:
    """ART's working folder for the check: given, else next to the JSON result (so inside the
    stage's saved output), else ./art-check."""
    if workdir is not None:
        return workdir
    return out.parent / "art-check" if out is not None else Path("art-check")


def server_log_path(workdir: Path, project: str, run_name: str = RUN_NAME) -> Path:
    """Where ART writes the server's log: `<art path>/<project>/models/<run_name>/logs/
    vllm-runtime.log` (art/utils/output_dirs.py:21, art/vllm_runtime.py:389-391)."""
    return workdir / "art" / project / "models" / run_name / "logs" / "vllm-runtime.log"


def log_tail(path: Path, lines: int = LOG_TAIL_LINES) -> list[str]:
    """The last `lines` lines of a log, or nothing if it was never written."""
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]


def inference_gpus(config: ArtGRPOConfig) -> str:
    """CUDA_VISIBLE_DEVICES of ART's server: GPU 1 when dedicated, else the training GPU's view."""
    ids = internal_config(config).get("inference_gpu_ids")
    return ",".join(str(i) for i in ids) if ids else os.environ.get("CUDA_VISIBLE_DEVICES", "0")


def driver_reachable(ld_library_path: str, has_file: Callable[[Path], bool] = Path.exists) -> bool:
    """Whether libcuda.so.1 is in one of these LD_LIBRARY_PATH entries."""
    return any(
        has_file(Path(entry) / DRIVER_LIBS[0])
        for entry in ld_library_path.split(os.pathsep)
        if entry
    )


def _libcuda_in_ldconfig() -> bool:
    try:
        cache = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, check=False)
    except OSError:
        return False
    return DRIVER_LIBS[0] in cache.stdout


def _art_server_env() -> tuple[Path, dict[str, str]]:
    """ART's runtime interpreter and the environment ART will hand its server, from ART's own
    (private) builder."""
    from art.vllm_runtime import _vllm_runtime_subprocess_env, ensure_vllm_runtime

    runtime_bin = Path(ensure_vllm_runtime())  # setup.sh built it; this finds it in the cache
    env = _vllm_runtime_subprocess_env([str(runtime_bin)])
    return runtime_bin.parent / "python", {str(k): str(v) for k, v in env.items()}


async def check_rollout_runtime(
    config: ArtGRPOConfig, workdir: Path, report: Callable[..., None]
) -> RuntimeCheck:
    drivers = prepare_art_server_env()  # as train_grpo does
    os.environ.setdefault("ART_DEDICATED_VLLM_TIMEOUT", str(SERVER_TIMEOUT_S))
    import art
    from art.local import LocalBackend

    runtime_python, server_env = _art_server_env()
    art_ld = server_env.get("LD_LIBRARY_PATH", "")
    in_cache = _libcuda_in_ldconfig()
    reachable = driver_reachable(art_ld)
    runner_env = {key: server_env.get(key) for key in ART_SERVER_ENV}
    server_log = server_log_path(workdir.resolve(), config.project)
    base: dict[str, Any] = {
        "server_log": str(server_log),
        "reward": config.reward.value,
        "gpu_mode": config.gpu_mode,
        "inference_gpus": inference_gpus(config),
        "drivers": drivers,
        "art_ld_library_path": art_ld,
        "server_env": runner_env,
        "driver_reachable": reachable,
        "libcuda_in_ldconfig": in_cache,
    }
    report(
        "art_runtime_env",
        **{k: v for k, v in base.items() if k != "drivers"},
        **drivers.model_dump(),
    )
    if runner_env != ART_SERVER_ENV:
        return RuntimeCheck(
            ok=False,
            **base,
            error=f"ART would hand its server {runner_env}, not {ART_SERVER_ENV}",
        )
    if reachable is False and not in_cache:
        return RuntimeCheck(
            ok=False,
            **base,
            error="no libcuda.so.1 on the LD_LIBRARY_PATH ART hands its server, nor in ldconfig",
        )
    probe = run_import_probe(
        runtime_python, server_env | {"CUDA_VISIBLE_DEVICES": inference_gpus(config)}
    )
    report("art_import_probe", **probe.model_dump())
    base["import_probe"] = probe
    if not probe.ok:
        return RuntimeCheck(ok=False, **base, error=f"import probe: {probe.error}")
    started = time.monotonic()
    backend = LocalBackend(path=art_path(workdir / "art"))
    try:
        model = art.TrainableModel(
            **trainable_model_kwargs(config, RUN_NAME),
            _internal_config=art.dev.InternalModelConfig(**internal_config(config)),
        )
        await model.register(backend)  # starts the server, as in train_grpo
        ready = time.monotonic() - started
        report("art_runtime_ready", seconds=round(ready, 1))
        reply = await model.openai_client().chat.completions.create(
            model=model.get_inference_name(),
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=8,
            temperature=0,
            logprobs=True,
        )
        text = reply.choices[0].message.content or ""
        tokens = reply.usage.completion_tokens if reply.usage else 0
        token_ids = has_token_ids(reply.choices[0])
    except Exception as exc:  # ART stops a server that failed to start before it raises
        tail = log_tail(server_log)
        report("art_server_log_tail", path=str(server_log), lines=tail)
        return RuntimeCheck(
            ok=False, **base, error=f"{type(exc).__name__}: {exc}", server_log_tail=tail
        )
    finally:
        await close_backend(backend)  # stops the server (LocalBackend._close_local_backend)
        # Keep the logs; the throwaway adapter is not worth pulling back.
        shutil.rmtree(server_log.parents[1] / "checkpoints", ignore_errors=True)
    return RuntimeCheck(
        ok=tokens > 0 and token_ids,
        **base,
        ready_seconds=round(ready, 1),
        reply=text,
        completion_tokens=tokens,
        token_ids=token_ids,
        error=reply_problem(tokens, token_ids),
    )


def reply_problem(tokens: int, token_ids: bool) -> str | None:
    if tokens <= 0:
        return "the server answered with no tokens"
    if not token_ids:
        return "the reply has no prompt_token_ids/token_ids, which ART trains on"
    return None


def run_check(config: ArtGRPOConfig, workdir: Path, report: Callable[..., None]) -> RuntimeCheck:
    return asyncio.run(check_rollout_runtime(config, workdir, report))
