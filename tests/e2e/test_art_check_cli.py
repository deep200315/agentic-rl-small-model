"""`arl art-runtime-check` leaves its JSON result behind whatever happens (the sixth smoke's
check crashed before writing one)."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from app import cli
from app.cli import app
from app.core.pipeline import ArtCheckFailed
from app.core.train.art_env import DriverAliases
from app.core.train.art_preflight import RuntimeCheck

ARGS = ["art-runtime-check", "--profile", "kaggle-t4", "--base-model", "/models/base"]


def failed_check() -> RuntimeCheck:
    return RuntimeCheck(
        ok=False,
        reward="verifiable",
        gpu_mode="dedicated",
        inference_gpus="1",
        drivers=DriverAliases(driver_dirs=[], aliases={}, ld_library_path=""),
        art_ld_library_path="",
        driver_reachable=True,
        libcuda_in_ldconfig=False,
        server_log="logs/art-check/vllm-runtime.log",
        server_log_tail=["ERROR engine"],
        error="engine failed",
    )


def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, behaviour: Any) -> Any:
    seen: dict[str, Path] = {}

    def fake(settings: Any, config: Any, folder: Path, echo: Any) -> RuntimeCheck:
        seen["folder"] = folder
        return behaviour()

    monkeypatch.setattr(cli, "gpu_art_check", fake)
    out = tmp_path / "logs" / "art-runtime-check.json"
    result = CliRunner().invoke(app, [*ARGS, "--out", str(out)])
    return result, out, seen


def test_a_failed_check_writes_the_full_result_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail() -> RuntimeCheck:
        raise ArtCheckFailed(failed_check())

    result, out, seen = run(monkeypatch, tmp_path, fail)

    assert result.exit_code == 1
    assert (
        "engine failed" in result.output and str(tmp_path / "logs" / "art-check") in result.output
    )
    assert json.loads(out.read_text())["server_log_tail"] == ["ERROR engine"]
    assert seen["folder"] == tmp_path / "logs" / "art-check"  # inside the saved output


def test_a_crash_in_the_check_still_writes_a_result_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def crash() -> RuntimeCheck:
        raise ValueError("8 validation errors for LogLine")

    result, out, _ = run(monkeypatch, tmp_path, crash)

    assert result.exit_code == 1
    assert json.loads(out.read_text()) == {
        "ok": False,
        "error": "ValueError: 8 validation errors for LogLine",
    }
