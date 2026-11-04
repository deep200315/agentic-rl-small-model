"""Every path ART receives resolves from ART's own working directory, not only from ours.

ART starts its vLLM server in its runtime's folder (art/vllm_runtime.py:591-596) and hands it
paths under the backend folder. In the tenth smoke the backend folder was relative (Kaggle's
results folders are), so the server found no LoRA adapter.
"""

from pathlib import Path

import pytest

from app.core.train.art_grpo import (
    ArtGRPOConfig,
    art_path,
    eval_run_name,
    model_source,
    trainable_model_kwargs,
)
from app.core.train.art_preflight import RUN_NAME, check_workdir, server_log_path
from app.schemas.reward import RewardKind

RESULTS = Path("gpu/results-kaggle-smoke")  # relative, as stage.sh sets them


def adapter(art: str, project: str, run_name: str) -> Path:
    """Where ART's server reads the first LoRA checkpoint (art/utils/output_dirs.py:21,33)."""
    return (
        Path(art) / project / "models" / run_name / "checkpoints" / "0000" / "adapter_config.json"
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "workspace" / "08-agentic-rl-small-model"
    (root / "weights" / "base").mkdir(parents=True)
    (root / "weights" / "base" / "config.json").write_text("{}")
    monkeypatch.chdir(root)
    return root


def from_arts_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = tmp_path / "art-cache" / "vllm_runtime" / "hash"
    runtime.mkdir(parents=True)
    monkeypatch.chdir(runtime)


@pytest.mark.parametrize(
    "folder",
    [
        RESULTS / "runlog" / "runs" / "grpo-verifiable",  # GRPO (art_grpo.train_grpo)
        RESULTS / "runlog" / "runs" / "smoke",  # the eval reads the GRPO run's folder
        check_workdir(None, RESULTS / "logs" / "art-runtime-check.json"),  # the check
    ],
)
def test_the_adapter_art_writes_resolves_from_arts_own_folder(
    tmp_path: Path, project: Path, monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    config = ArtGRPOConfig(reward=RewardKind.VERIFIABLE)
    art = art_path(folder / "art")
    written = adapter(art, config.project, RUN_NAME)
    written.parent.mkdir(parents=True)
    written.write_text("{}")  # ART's trainer, in our working directory

    from_arts_folder(tmp_path, monkeypatch)

    assert Path(art).is_absolute() and written.is_file()  # ART's server finds it
    relative = adapter(str(folder / "art"), config.project, RUN_NAME)
    assert not relative.exists()  # the tenth smoke: the relative path points nowhere


def test_a_local_base_model_is_absolute_and_a_hub_id_is_left_alone(
    tmp_path: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = model_source("weights/base")
    config = ArtGRPOConfig(reward=RewardKind.JUDGE, base_model="weights/base")
    kwargs = trainable_model_kwargs(config, eval_run_name("grpo-judge", baseline=True))

    from_arts_folder(tmp_path, monkeypatch)

    assert Path(local).is_absolute() and (Path(local) / "config.json").is_file()
    assert kwargs["base_model"] == local and kwargs["run_name"] == "grpo-judge-baseline"
    assert model_source("Qwen/Qwen3-4B-Instruct-2507") == "Qwen/Qwen3-4B-Instruct-2507"


def test_the_checks_server_log_is_reported_absolute(project: Path) -> None:
    workdir = check_workdir(None, RESULTS / "logs" / "art-runtime-check.json")
    log = server_log_path(workdir.resolve(), "arl-bank")
    assert log.is_absolute() and log.is_relative_to(project)
