"""On the GPU host (after gpu/setup.sh): the trainer APIs the GPU stages call exist.

These are the names that could only be checked against the installed versions there (ART
0.5.23 and the TRL it pins), so a wrong one fails here in seconds instead of mid-run.
"""

import inspect

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_a_cuda_device_is_visible() -> None:
    assert torch.cuda.device_count() >= 1


def test_art_offers_what_the_grpo_stage_uses() -> None:
    art = pytest.importorskip("art")
    from art.local import LocalBackend

    for name in ("TrainableModel", "Trajectory", "TrajectoryGroup", "gather_trajectory_groups"):
        assert hasattr(art, name), name
    assert hasattr(art.dev, "InternalModelConfig")
    assert hasattr(LocalBackend, "train")


def test_trl_sft_config_takes_the_arguments_the_sft_stage_passes() -> None:
    trl = pytest.importorskip("trl")
    parameters = inspect.signature(trl.SFTConfig).parameters
    for name in ("completion_only_loss", "max_length", "max_steps", "report_to"):
        assert name in parameters, name
