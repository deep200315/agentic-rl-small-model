"""The GPU stages open their runlog runs and hand the trainer the recorder (trainers faked)."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from runlog.core.validate import validate_run

from app.config import Settings
from app.core import pipeline
from app.core.env.kaavali import Provenance, ScriptedAgent
from app.core.eval.agents import JudgeChoice
from app.core.eval.metrics import evaluate
from app.core.pipeline import _in_process
from app.core.runlog_io import Recorder
from app.core.train.art_grpo import ArtGRPOConfig
from app.core.train.session import SessionClock
from app.core.train.sft import SFTRunConfig
from app.schemas.reward import RewardKind
from app.schemas.run import RunKind, RunSummary


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
        ledger_path=tmp_path / "ledger.json",
        azure_env_file=tmp_path / "missing.env",
    )


def manifest(run_dir: Path) -> dict[str, Any]:
    return dict(json.loads((run_dir / "manifest.json").read_text()))


def test_grpo_stage_runs_the_trainer_inside_a_grpo_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def trainer(
        config: ArtGRPOConfig,
        tasks: list[Any],
        judge: Any,
        run_id: str,
        runs_dir: Path,
        clock: SessionClock,
        recorder: Recorder | None,
    ) -> RunSummary:
        assert recorder is not None and clock.remaining_s() > 0
        seen.update(run_id=run_id, tasks=len(tasks), judge=judge.name)
        recorder.run.log("info", "train_step", step=0, mean_reward=0.5)
        return RunSummary(
            id=run_id,
            kind=RunKind.GRPO,
            provenance=Provenance.REAL,
            created_at=datetime.now(UTC),
            model=config.base_model,
            trainer="fake",
        )

    monkeypatch.setattr(pipeline, "grpo_trainer", trainer)
    pipeline.gpu_grpo(settings, ArtGRPOConfig(reward=RewardKind.MIX), JudgeChoice.FAKE)
    [run_dir] = (settings.runs_dir / "grpo").iterdir()
    assert run_dir.name.startswith("grpo-mix-")  # one runlog run per session
    assert validate_run(run_dir).ok
    assert seen == {"run_id": "grpo-mix", "tasks": 280, "judge": "keyword-judge"}
    m = manifest(run_dir)
    assert m["status"] == "succeeded" and set(m["models"]) == {"policy"}  # no judge model
    assert m["config"]["reward"] == "mix" and m["dataset"]["item_count"] == 280


def test_sft_stage_runs_the_trainer_inside_an_sft_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def trainer(
        config: SFTRunConfig,
        run_id: str,
        runs_dir: Path,
        clock: SessionClock,
        recorder: Recorder | None,
    ) -> Path:
        assert clock.remaining_s() > 0
        assert recorder is not None
        recorder.run.log("info", "train_log", loss=1.25, step=5)
        return config.out / "merged"

    monkeypatch.setattr(pipeline, "sft_trainer", trainer)
    merged = pipeline.gpu_sft(settings, SFTRunConfig(out=settings.data_dir / "sft"))
    [run_dir] = (settings.runs_dir / "sft").iterdir()
    assert validate_run(run_dir).ok and merged == settings.data_dir / "sft" / "merged"
    assert "train_log" in (run_dir / "run.log").read_text()
    assert manifest(run_dir)["budget"]["note"] == "supervised fine-tuning: no model calls"


def test_eval_of_a_trained_checkpoint_writes_an_eval_run_and_a_valid_runlog_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def served(
        config: ArtGRPOConfig,
        run_folder: Path,
        tasks: list[Any],
        *,
        trials: int,
        settings: Settings,
        recorder: Recorder | None,
        baseline: bool = False,
    ) -> tuple[list[Any], float, str, int]:
        label = "bank-verifiable (step 40)"
        agents = _in_process(lambda t, k: ScriptedAgent(gullibility=0, noise=0), "fake")
        assert recorder is not None and run_folder.name == "grpo-verifiable"
        episodes, wall = evaluate(
            tasks[:3], agents(recorder), trials=trials, recorder=recorder, arm=label
        )
        return episodes, wall, label, 40

    monkeypatch.setattr(pipeline, "evaluate_checkpoint", served)
    priced = settings.model_copy(
        update={"gpu_usd_per_hour": 0.5, "gpu_price_source": "reference T4 rate (test)"}
    )
    folder = pipeline.gpu_eval_trained(
        priced, ArtGRPOConfig(reward=RewardKind.VERIFIABLE), "grpo-verifiable", trials=2
    )
    result = json.loads((folder / "eval.json").read_text())
    assert result["role"] == "policy" and result["episodes"] == 6 and result["resolved"] == 6
    assert result["cost_basis"] == "gpu_time" and result["cost_per_resolved_usd"] is not None
    notes = json.loads((folder / "run.json").read_text())["notes"]
    assert (
        notes == "cost per resolved ticket priced at 0.5 $/h of GPU time (reference T4 rate (test))"
    )
    [run_dir] = (settings.runs_dir / "eval").iterdir()
    assert validate_run(run_dir).ok
