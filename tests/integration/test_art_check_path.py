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
REAL_CUDART = "/rt/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13"
STUB_CUDART = "/rt/.venv/lib/python3.12/site-packages/tilelang/lib/libcudart_stub.so"
FAKE_PACKAGES = {
    # ART's plugin loads tilelang on CUDA; flashinfer binds its handle on import.
    "art_vllm_runtime/__init__.py": "",
    "art_vllm_runtime/patches.py": (
        "import sys, types\n"
        "def apply_vllm_runtime_patches():\n"
        "    sys.modules['tilelang'] = types.ModuleType('tilelang')\n"
    ),
    "flashinfer/__init__.py": "",
    "flashinfer/comm/__init__.py": "",
    "flashinfer/comm/cuda_ipc.py": (
        "import os, types\n"
        "if os.environ['FAKE_CUDART'] == 'raise':\n"
        "    raise AttributeError('libcudart_stub.so: undefined symbol: cudaDeviceReset')\n"
        "lib = types.SimpleNamespace(_name=os.environ['FAKE_CUDART'])\n"
        "cudart = types.SimpleNamespace(lib=lib)\n"
    ),
    "vllm/__init__.py": "",
    "vllm/model_executor/__init__.py": "",
    "vllm/model_executor/warmup/__init__.py": "",
    "vllm/model_executor/warmup/kernel_warmup.py": "",
    "vllm/model_executor/warmup/minimax_m3_msa_warmup.py": "import flashinfer.comm.cuda_ipc\n",
    "vllm/compilation/__init__.py": "",
    "vllm/compilation/backends.py": "import flashinfer.comm.cuda_ipc\n",
}


def fake_runtime(root: Path) -> tuple[Path, Path]:
    """ART's runtime venv as the probe uses it: an interpreter (this one) and its packages."""
    server = root / "runtime" / ".venv" / "bin" / "art-vllm-runtime-server"
    server.parent.mkdir(parents=True)
    server.write_text("")
    (server.parent / "python").symlink_to(sys.executable)
    packages = root / "runtime-packages"
    for name, source in FAKE_PACKAGES.items():
        (packages / name).parent.mkdir(parents=True, exist_ok=True)
        (packages / name).write_text(source)
    return server, packages


def fake_art(
    driver_dir: Path,
    *,
    server: str,
    drops: tuple[str, ...] = (),
    cudart: str = REAL_CUDART,
    token_ids: bool = True,
) -> dict[str, ModuleType]:
    """`art`, `art.local` and `art.vllm_runtime` as the check uses them. server: fail | answer;
    `drops`: variables the fake server environment loses (ART copies os.environ); `token_ids`:
    whether the reply carries the token ids ART's client attaches."""
    calls: dict[str, Any] = {"closed": 0}

    class LocalBackend:
        def __init__(self, *, path: str) -> None:
            # ART's server runs in its runtime's folder, so a relative path would not resolve.
            assert Path(path).is_absolute(), path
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
                ids = {"prompt_token_ids": [1, 2, 3], "token_ids": [4, 5]} if token_ids else {}
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message, model_extra=ids)],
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
    runtime_bin, packages = fake_runtime(driver_dir.parent)
    runtime.ensure_vllm_runtime = lambda: runtime_bin  # type: ignore[attr-defined]

    def server_env(cmd: list[str]) -> dict[str, str]:  # like ART: a copy of os.environ
        env = {k: v for k, v in os.environ.items() if k not in drops}
        return env | {
            "LD_LIBRARY_PATH": f"/rt/nvidia/cu13/lib:{driver_dir}",
            "PYTHONPATH": str(packages),
            "FAKE_CUDART": cudart,
        }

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
    assert check["token_ids"] is True
    probe = check["import_probe"]
    assert probe["ok"] and probe["cudart"] == REAL_CUDART and probe["tilelang_loaded"] is True
    assert check["ready_seconds"] is not None and check["server_log_tail"] == []
    request = modules["art"].calls["request"]  # type: ignore[attr-defined]
    assert request["max_tokens"] == 8 and request["model"] == "bank-verifiable"
    assert request["logprobs"] is True  # as a rollout asks
    assert validate_run(run_dir).ok
    assert events(run_dir)["run_ended"]["fields"]["status"] == "succeeded"
    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]


def test_a_reply_without_token_ids_fails_the_check_and_stops_the_server(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eleventh smoke: ART refuses to train on a Choice without vLLM's token ids."""
    modules = fake_art(stage, server="answer", token_ids=False)
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 1
    check = json.loads(out.read_text())
    assert (check["ok"], check["completion_tokens"], check["token_ids"]) == (False, 2, False)
    assert "prompt_token_ids/token_ids" in check["error"]
    assert modules["art"].calls["closed"] == 1  # type: ignore[attr-defined]
    assert validate_run(run_dir).ok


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


@pytest.mark.parametrize(
    ("cudart", "message"),
    [
        (STUB_CUDART, "libcudart_stub.so"),  # bound to tilelang's stub
        ("raise", "undefined symbol: cudaDeviceReset"),  # the ninth smoke's import error
    ],
)
def test_a_flashinfer_bound_to_the_stub_stops_before_any_model_loads(
    tmp_path: Path, stage: Path, monkeypatch: pytest.MonkeyPatch, cudart: str, message: str
) -> None:
    modules = fake_art(stage, server="answer", cudart=cudart)
    install(monkeypatch, modules)

    result, out, run_dir = invoke(tmp_path)

    assert result.exit_code == 1
    check = json.loads(out.read_text())
    assert check["import_probe"]["ok"] is False and message in check["error"]
    assert modules["art"].calls["closed"] == 0  # type: ignore[attr-defined]
    assert validate_run(run_dir).ok
    assert "art_import_probe" in events(run_dir)
