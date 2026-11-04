"""`arl art-runtime-check` through its whole code path on a CPU, with only ART stubbed.

The command, `gpu_art_check` with its real runlog run, `run_check` and `check_rollout_runtime`
all run for real; `art` is an in-memory stand-in that writes the server log where ART does
(<art path>/<project>/models/<run name>/logs/vllm-runtime.log) and then fails or answers. A
bookkeeping bug like the sixth smoke's (a runlog field type) fails here, not on Kaggle.
"""

import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from runlog.core.validate import validate_run
from typer.testing import CliRunner

from app.cli import app

ENGINE_ERROR = "RuntimeError: CUDA error: no kernel image is available for execution"


def fake_art(
    driver_dir: Path, *, server: str, drops: tuple[str, ...] = ()
) -> dict[str, ModuleType]:
    """`art`, `art.local` and `art.vllm_runtime` as the check uses them. server: fail | answer;
    `drops`: variables the fake server environment loses (ART copies os.environ)."""
    calls: dict[str, Any] = {"closed": 0}

    class LocalBackend:
        def __init__(self, *, path: str) -> None:
            self.path = Path(path)

        async def close(self) -> None:
            calls["closed"] += 1

    class TrainableModel:
        def __init__(self, **kwargs: Any) -> None:
            assert {"name", "run_name", "project", "base_model", "_internal_config"} <= set(kwargs)
            self.kwargs = kwargs

        async def register(self, backend: LocalBackend) -> None:
            folder = backend.path / self.kwargs["project"] / "models" / self.kwargs["run_name"]
            (folder / "checkpoints" / "0000").mkdir(parents=True)
            (folder / "logs").mkdir()
            log = ["INFO loading weights", "ERROR EngineCore failed to start", ENGINE_ERROR]
            (folder / "logs" / "vllm-runtime.log").write_text("\n".join(log) + "\n")
            if server == "fail":
                raise RuntimeError("vLLM subprocess failed during startup: Engine core failed")

        def get_inference_name(self) -> str:
            return str(self.kwargs["name"])

        def openai_client(self) -> Any:
            async def create(**request: Any) -> Any:
                calls["request"] = request
                message = SimpleNamespace(content="ready")
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message)],
                    usage=SimpleNamespace(completion_tokens=2),
                )

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    art = ModuleType("art")
    art.TrainableModel = TrainableModel  # type: ignore[attr-defined]
    art.dev = SimpleNamespace(InternalModelConfig=dict)  # type: ignore[attr-defined]
    art.calls = calls  # type: ignore[attr-defined]
    local = ModuleType("art.local")
    local.LocalBackend = LocalBackend  # type: ignore[attr-defined]
    runtime = ModuleType("art.vllm_runtime")
    runtime.ensure_vllm_runtime = lambda: Path("/rt/.venv/bin/art-vllm-runtime-server")  # type: ignore[attr-defined]

    def server_env(cmd: list[str]) -> dict[str, str]:  # like ART: a copy of os.environ
        env = {k: v for k, v in os.environ.items() if k not in drops}
        return env | {"LD_LIBRARY_PATH": f"/rt/nvidia/cu13/lib:{driver_dir}"}

    runtime._vllm_runtime_subprocess_env = server_env  # type: ignore[attr-defined]
    return {"art": art, "art.local": local, "art.vllm_runtime": runtime}


@pytest.fixture
def stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Settings like the Kaggle smoke's, a driver folder ART keeps, and no real aliases."""
    monkeypatch.setenv("ARL_RUNS_DIR", str(tmp_path / "runlog"))
    monkeypatch.setenv("ARL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ARL_LEDGER_PATH", str(tmp_path / "ledger.json"))
    monkeypatch.setenv("ARL_AZURE_ENV_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib")  # nothing to alias on this machine
    monkeypatch.setenv("ART_DEDICATED_VLLM_TIMEOUT", "600")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")  # the check must override it
    driver = tmp_path / "driver"
    driver.mkdir()
    (driver / "libcuda.so.1").write_text("")
    return driver


def install(monkeypatch: pytest.MonkeyPatch, modules: dict[str, ModuleType]) -> None:
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def invoke(tmp_path: Path) -> tuple[Any, Path, Path]:
    out = tmp_path / "logs" / "art-runtime-check.json"
    args = ["art-runtime-check", "--profile", "kaggle-t4", "--base-model", "/models/base"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    [run_dir] = (tmp_path / "runlog" / "preflight").iterdir()
    return result, out, run_dir


def events(run_dir: Path) -> dict[str, dict[str, Any]]:
    lines = (run_dir / "run.log").read_text().splitlines()
    return {line["event"]: line for line in map(json.loads, lines)}


def test_a_server_that_fails_to_start_leaves_its_log_tail_everywhere(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = fake_art(stage, server="fail")
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 1, result.output
    assert ENGINE_ERROR in result.output  # the kernel log
    check = json.loads(out.read_text())
    assert check["ok"] is False and check["server_log_tail"][-1] == ENGINE_ERROR
    assert check["server_env"] == {"VLLM_USE_V2_MODEL_RUNNER": "0"}
    assert check["inference_gpus"] == "1" and check["driver_reachable"] is True
    server_log = Path(check["server_log"])
    assert server_log.is_relative_to(tmp_path / "logs" / "art-check")  # inside the output
    assert server_log.is_file() and not (server_log.parents[1] / "checkpoints").exists()
    assert validate_run(run_dir).ok
    logged = events(run_dir)
    assert ENGINE_ERROR in logged["art_server_log_tail"]["fields"]["lines"]
    assert logged["run_ended"]["fields"]["status"] == "failed"
    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]


def test_a_server_that_answers_passes_and_is_stopped(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = fake_art(stage, server="answer")
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 0, result.output
    check = json.loads(out.read_text())
    assert (check["ok"], check["reply"], check["completion_tokens"]) == (True, "ready", 2)
    assert check["ready_seconds"] is not None and check["server_log_tail"] == []
    request = modules["art"].calls["request"]  # type: ignore[attr-defined]
    assert request["max_tokens"] == 8 and request["model"] == "bank-verifiable"
    assert validate_run(run_dir).ok
    assert events(run_dir)["run_ended"]["fields"]["status"] == "succeeded"
    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]


def test_no_reachable_driver_stops_before_any_model_loads(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modules = fake_art(tmp_path / "no-driver-here", server="answer")
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 1
    check = json.loads(out.read_text())
    assert check["driver_reachable"] is False and "no libcuda.so.1" in check["error"]
    assert modules["art"].calls["closed"] == 0  # type: ignore[attr-defined]
    assert validate_run(run_dir).ok


def test_a_server_environment_without_the_v1_runner_stops_before_any_model_loads(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eighth smoke: vLLM's V2 runner breaks ART's patch at engine start."""
    modules = fake_art(stage, server="answer", drops=("VLLM_USE_V2_MODEL_RUNNER",))
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 1
    check = json.loads(out.read_text())
    assert check["server_env"] == {"VLLM_USE_V2_MODEL_RUNNER": None}
    assert "VLLM_USE_V2_MODEL_RUNNER" in check["error"]
    assert modules["art"].calls["closed"] == 0  # type: ignore[attr-defined]
    assert validate_run(run_dir).ok
