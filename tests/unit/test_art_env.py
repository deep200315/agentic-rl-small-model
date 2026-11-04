"""The environment ART's vLLM rollout server gets: the driver and the GPU index must survive.

ART 0.5.23 copies this process's environment, drops every LD_LIBRARY_PATH entry containing
"/nvidia/" and sets CUDA_VISIBLE_DEVICES from the launch config (art/vllm_runtime.py:297,
344-347, 402). `art_server_env` below is that rule; tests/gpu checks the same against ART's own
code on the GPU host.
"""

import os
from pathlib import Path

import pytest

from app.core.train.art_env import (
    ART_DROPS,
    ART_SERVER_ENV,
    apply_driver_aliases,
    art_keeps,
    plan_driver_aliases,
    prepare_art_server_env,
)
from app.core.train.art_preflight import (
    check_workdir,
    driver_reachable,
    inference_gpus,
    log_tail,
    server_log_path,
)
from app.core.train.profiles import GPUProfile, grpo_config
from app.schemas.reward import RewardKind

KAGGLE = "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
DRIVER = "/usr/local/nvidia/lib64"


def has_driver(path: Path) -> bool:
    return str(path.parent) == DRIVER and path.name in ("libcuda.so.1", "libnvidia-ml.so.1")


def art_server_env(env: dict[str, str], gpus: str) -> dict[str, str]:
    """What ART 0.5.23 hands its server (its own venv's CUDA libraries first)."""
    inherited = [e for e in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if art_keeps(e)]
    path = os.pathsep.join(["/rt/.venv/lib/python3.12/site-packages/nvidia/cu13/lib", *inherited])
    return {**env, "LD_LIBRARY_PATH": path, "CUDA_VISIBLE_DEVICES": gpus}


def test_without_aliases_arts_server_loses_the_kaggle_driver() -> None:
    """The fourth smoke: the driver was only under /usr/local/nvidia/."""
    server = art_server_env({"LD_LIBRARY_PATH": KAGGLE}, "1")
    assert not driver_reachable(server["LD_LIBRARY_PATH"], has_driver)


def test_the_aliased_environment_keeps_the_driver_and_gpu_1_for_the_verifiable_run() -> None:
    plan = plan_driver_aliases(KAGGLE, Path("/tmp/arl-driver-libs"), has_driver)
    assert plan.driver_dirs == [DRIVER]
    assert plan.aliases == {"/tmp/arl-driver-libs/driver-0": DRIVER}
    assert plan.ld_library_path == f"/tmp/arl-driver-libs/driver-0:{KAGGLE}"

    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.VERIFIABLE)  # dedicated: GPU 1
    server = art_server_env({"LD_LIBRARY_PATH": plan.ld_library_path}, inference_gpus(config))
    entries = server["LD_LIBRARY_PATH"].split(os.pathsep)
    assert "/tmp/arl-driver-libs/driver-0" in entries  # ART keeps the alias
    assert server["CUDA_VISIBLE_DEVICES"] == "1"


def test_the_shared_runs_server_uses_the_training_processes_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = grpo_config(GPUProfile.KAGGLE_T4, RewardKind.JUDGE)  # shared: no inference_gpu_ids
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert inference_gpus(config) == "0"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert inference_gpus(config) == "0"


def test_nothing_changes_where_art_already_keeps_the_driver() -> None:
    elsewhere = "/usr/lib/x86_64-linux-gnu:/opt/cuda/lib64"
    plan = plan_driver_aliases(elsewhere, has_file=lambda p: "x86_64" in str(p))
    assert plan.aliases == {} and plan.ld_library_path == elsewhere
    assert plan.driver_dirs == ["/usr/lib/x86_64-linux-gnu"]


def test_an_alias_root_art_would_drop_is_refused() -> None:
    with pytest.raises(ValueError, match=ART_DROPS):
        plan_driver_aliases(KAGGLE, Path("/opt/nvidia/aliases"), has_driver)


def test_aliases_are_real_symlinks_and_rerunning_replaces_them(tmp_path: Path) -> None:
    driver = tmp_path / "usr" / "local" / "nvidia" / "lib64"
    driver.mkdir(parents=True)
    (driver / "libcuda.so.1").write_text("driver")
    env = {"LD_LIBRARY_PATH": f"{driver}:/usr/local/cuda/lib64"}

    plan = apply_driver_aliases(env, alias_root=tmp_path / "aliases")
    again = apply_driver_aliases({"LD_LIBRARY_PATH": f"{driver}"}, alias_root=tmp_path / "aliases")

    [alias] = plan.aliases
    assert (Path(alias) / "libcuda.so.1").read_text() == "driver"
    assert env["LD_LIBRARY_PATH"].startswith(f"{alias}:")
    assert list(again.aliases) == [alias] and Path(alias).is_symlink()
    assert driver_reachable(art_server_env(env, "1")["LD_LIBRARY_PATH"])


def test_a_driver_listed_twice_gets_one_alias() -> None:
    """Kaggle's LD_LIBRARY_PATH lists /usr/local/nvidia/lib64 twice (the fifth smoke)."""
    plan = plan_driver_aliases(f"{KAGGLE}:{DRIVER}", Path("/tmp/a"), has_driver)
    assert plan.aliases == {"/tmp/a/driver-0": DRIVER}


def test_the_checks_server_log_lands_inside_the_saved_output() -> None:
    """The fifth smoke's vLLM log stayed in /tmp: the working folder now follows --out."""
    out = Path("gpu/results-kaggle-smoke/logs/art-runtime-check.json")
    workdir = check_workdir(None, out)
    assert workdir == Path("gpu/results-kaggle-smoke/logs/art-check")
    assert server_log_path(workdir, "arl-bank") == workdir / (
        "art/arl-bank/models/preflight/logs/vllm-runtime.log"
    )
    assert check_workdir(Path("/elsewhere"), out) == Path("/elsewhere")
    assert check_workdir(None, None) == Path("art-check")


def test_log_tail_returns_the_last_lines_or_nothing(tmp_path: Path) -> None:
    log = tmp_path / "vllm-runtime.log"
    assert log_tail(log) == []
    log.write_text("".join(f"line {i}\n" for i in range(100)))
    assert log_tail(log, 3) == ["line 97", "line 98", "line 99"]


def test_arts_server_runs_vllms_v1_runner_with_the_driver_aliases(tmp_path: Path) -> None:
    """The eighth smoke: ART's policy-span patch fails on the V2 runner's profile run."""
    driver = tmp_path / "usr" / "local" / "nvidia" / "lib64"
    driver.mkdir(parents=True)
    (driver / "libcuda.so.1").write_text("")
    env = {"LD_LIBRARY_PATH": str(driver), "VLLM_USE_V2_MODEL_RUNNER": "1"}

    drivers = prepare_art_server_env(env, alias_root=tmp_path / "aliases")

    assert ART_SERVER_ENV == {"VLLM_USE_V2_MODEL_RUNNER": "0"}
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "0"  # set explicitly, over any earlier value
    server = art_server_env(env, "1")
    assert server["VLLM_USE_V2_MODEL_RUNNER"] == "0" and server["CUDA_VISIBLE_DEVICES"] == "1"
    assert list(drivers.aliases) and driver_reachable(server["LD_LIBRARY_PATH"])
