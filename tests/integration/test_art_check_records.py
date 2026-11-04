"""`gpu_art_check` end to end through a real runlog run, with ART's server faked.

The sixth Kaggle smoke stopped 8 s into the check: runlog's run.log takes only scalars, and the
check logged a list of driver folders. These run the same event shapes through `open_run`.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from runlog.core.validate import validate_run

from app.config import Settings
from app.core import pipeline
from app.core.pipeline import ArtCheckFailed, gpu_art_check
from app.core.train import art_preflight
from app.core.train.art_env import DriverAliases
from app.core.train.art_preflight import RuntimeCheck
from app.core.train.profiles import GPUProfile, grpo_config
from app.schemas.reward import RewardKind

DRIVERS = DriverAliases(
    driver_dirs=["/usr/local/nvidia/lib64", "/usr/local/nvidia/lib64"],
    aliases={"/tmp/arl-driver-libs/driver-0": "/usr/local/nvidia/lib64"},
    ld_library_path="/tmp/arl-driver-libs/driver-0:/usr/local/nvidia/lib64",
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / "runlog",
        ledger_path=tmp_path / "ledger.json",
        azure_env_file=tmp_path / "none",
    )


def fake_check(ok: bool) -> Any:
    """A stand-in for run_check that reports what the real one reports, shapes included."""

    def run(config: Any, workdir: Path, report: Any) -> RuntimeCheck:
        base: dict[str, Any] = {
            "reward": config.reward.value,
            "gpu_mode": config.gpu_mode,
            "inference_gpus": "1",
            "server_log": str(workdir / "vllm-runtime.log"),
            "art_ld_library_path": DRIVERS.ld_library_path,
            "driver_reachable": True,
            "libcuda_in_ldconfig": False,
        }
        report("art_runtime_env", **base, **DRIVERS.model_dump())
        if not ok:
            lines = ["ERROR EngineCore failed", "RuntimeError: no kernel image"]
            report("art_server_log_tail", path=base["server_log"], lines=lines)
            return RuntimeCheck(
                ok=False, drivers=DRIVERS, error="engine failed", server_log_tail=lines, **base
            )
        report("art_runtime_ready", seconds=61.5)
        return RuntimeCheck(
            ok=True, drivers=DRIVERS, ready_seconds=61.5, reply="ready", completion_tokens=2, **base
        )

    return run


def run_dir(settings: Settings) -> Path:
    [folder] = (settings.runs_dir / "preflight").iterdir()
    return folder


def events(folder: Path) -> dict[str, dict[str, Any]]:
    lines = [json.loads(line) for line in (folder / "run.log").read_text().splitlines()]
    return {line["event"]: line for line in lines}


def test_a_failing_check_closes_a_valid_failed_run_with_the_server_log_tail(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(art_preflight, "run_check", fake_check(ok=False))
    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE)
    echoed: list[str] = []

    with pytest.raises(ArtCheckFailed, match="engine failed") as failed:
        gpu_art_check(settings, config, tmp_path / "art-check", echoed.append)

    assert failed.value.result.server_log_tail[-1] == "RuntimeError: no kernel image"
    folder = run_dir(settings)
    assert validate_run(folder).ok
    logged = events(folder)
    assert json.loads(logged["art_runtime_env"]["fields"]["driver_dirs"]) == DRIVERS.driver_dirs
    assert json.loads(logged["art_runtime_env"]["fields"]["aliases"]) == DRIVERS.aliases
    assert logged["art_server_log_tail"]["level"] == "error"
    assert "no kernel image" in logged["art_server_log_tail"]["fields"]["lines"]
    assert logged["run_ended"]["fields"]["status"] == "failed"
    assert any('"event": "art_server_log_tail"' in line for line in echoed)


def test_a_passing_check_closes_a_valid_succeeded_run(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(art_preflight, "run_check", fake_check(ok=True))
    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE)

    result = gpu_art_check(settings, config, tmp_path / "art-check", lambda line: None)

    assert result.ok and result.completion_tokens == 2
    folder = run_dir(settings)
    assert validate_run(folder).ok
    logged = events(folder)
    assert logged["art_runtime_check"]["fields"]["ok"] is True
    assert logged["run_ended"]["fields"]["status"] == "succeeded"
    assert pipeline.ArtCheckFailed is ArtCheckFailed
