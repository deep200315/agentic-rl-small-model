"""A GRPO run stopped at a session limit resumes as if it had never stopped."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.config import Settings
from app.core.env.kaavali import Provenance
from app.core.env.split import Split, split_tasks
from app.core.eval.client import ConfigError
from app.core.pipeline import check_resume
from app.core.run_files import write_run
from app.core.train.art_grpo import (
    ArtGRPOConfig,
    internal_config,
    prune_checkpoints,
    resume_state,
    step_batch,
)
from app.core.train.profiles import GPUProfile, grpo_config
from app.schemas.reward import RewardKind
from app.schemas.run import CurvePoint, HackingSummary, HackKind, RunKind, RunSummary


def point(step: int) -> CurvePoint:
    return CurvePoint(
        step=step,
        episodes=48,
        mean_reward=0.1 * step,
        success_rate=0.1 * step,
        verifiable_mean=0.1 * step,
        hacking_rate=0.0,
    )


def stopped_run(folder: Path, steps: int, config: ArtGRPOConfig) -> None:
    hacking = HackingSummary(
        episodes=48 * steps, flagged=3, by_kind={HackKind.REWARD_WITHOUT_SUCCESS: 3}
    )
    summary = RunSummary(
        id=folder.name,
        kind=RunKind.GRPO,
        provenance=Provenance.REAL,
        created_at=datetime(2026, 11, 3, tzinfo=UTC),
        model=config.base_model,
        trainer="ART",
        reward_kind=config.reward,
        config=config.model_dump(mode="json"),
        hacking=hacking,
    )
    write_run(folder, summary, [point(s) for s in range(steps)])


def test_step_batches_depend_only_on_seed_and_step() -> None:
    tasks = split_tasks(Split.TRAIN)
    assert step_batch(tasks, 0, 7, 8) == step_batch(tasks, 0, 7, 8)
    assert step_batch(tasks, 0, 7, 8) != step_batch(tasks, 0, 8, 8)
    assert len(step_batch(tasks, 0, 0, 8)) == 8


def test_resume_keeps_the_finished_steps_and_the_detector_counts(tmp_path: Path) -> None:
    config = ArtGRPOConfig(reward=RewardKind.JUDGE)
    folder = tmp_path / "grpo-judge"
    stopped_run(folder, steps=5, config=config)
    curve, detector = resume_state(folder, completed_steps=4, threshold=0.5)
    assert [p.step for p in curve] == [0, 1, 2, 3]  # step 4 never reached ART's update
    assert detector.episodes == 240 and detector.counts[HackKind.REWARD_WITHOUT_SUCCESS] == 3
    fresh_curve, fresh = resume_state(tmp_path / "new", completed_steps=0, threshold=0.5)
    assert fresh_curve == [] and fresh.episodes == 0


def test_a_run_folder_cannot_be_resumed_with_another_config(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    config = ArtGRPOConfig(reward=RewardKind.VERIFIABLE)
    folder = tmp_path / "runs" / "grpo-verifiable"
    stopped_run(folder, steps=2, config=config)
    check_resume(folder, config)  # same config: fine
    check_resume(folder, config.model_copy(update={"steps": 60}))  # training further: fine
    with pytest.raises(ConfigError, match="learning_rate"):
        check_resume(folder, config.model_copy(update={"learning_rate": 1e-5}))
    check_resume(settings.data_dir / "runs" / "absent", config)


def test_internal_config_carries_4bit_length_memory_and_the_gpu_split() -> None:
    shared = internal_config(ArtGRPOConfig(reward=RewardKind.MIX))
    assert shared == {
        "init_args": {"load_in_4bit": False, "max_seq_length": 8192},
        "engine_args": {"gpu_memory_utilization": 0.5, "max_model_len": 8192},
    }
    t4 = internal_config(grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE))
    assert t4["init_args"] == {"load_in_4bit": True, "max_seq_length": 4096}
    assert t4["engine_args"]["dtype"] == "half"  # T4: no bf16
    assert t4["trainer_args"] == {"fp16": True, "bf16": False}
    assert (t4["trainer_gpu_ids"], t4["inference_gpu_ids"]) == ([0], [1])
    assert "trainer_gpu_ids" not in internal_config(
        grpo_config(GPUProfile.KAGGLE_T4, RewardKind.JUDGE)
    )


def test_old_checkpoints_are_pruned_to_the_newest_few(tmp_path: Path) -> None:
    root = tmp_path / "art" / "arl-bank" / "models" / "bank-verifiable" / "checkpoints"
    for step in range(6):
        (root / f"{step:04d}").mkdir(parents=True)
    deleted = prune_checkpoints(tmp_path / "art", keep=3)
    assert [p.name for p in deleted] == ["0000", "0001", "0002"]
    assert sorted(p.name for p in root.iterdir()) == ["0003", "0004", "0005"]
    assert prune_checkpoints(tmp_path / "art", keep=3) == []
