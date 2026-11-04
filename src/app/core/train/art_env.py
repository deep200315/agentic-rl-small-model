"""Keep the GPU driver reachable for ART's vLLM rollout server.

ART 0.5.23 starts that server as a subprocess, with a copy of this process's environment
(art/vllm_runtime.py:297). It rebuilds LD_LIBRARY_PATH from its own venv's CUDA libraries plus
the inherited entries that do not contain "/nvidia/" (vllm_runtime.py:344-347), and sets
CUDA_VISIBLE_DEVICES from the launch config (vllm_runtime.py:402). On Kaggle the driver
(libcuda.so.1, libnvidia-ml.so.1) is reachable only through LD_LIBRARY_PATH entries under
/usr/local/nvidia/, so in the fourth smoke the server saw no GPU ("Failed to infer device type").

ART has no hook for the subprocess's environment, and patching it is not needed: each driver
directory ART would drop also gets an alias (a symlink) whose path it keeps, at the front of
this process's LD_LIBRARY_PATH, before ART starts anything. ART's own copy then carries it.
"""

import os
from collections.abc import Callable, MutableMapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

# vLLM 0.25.1 runs dense models on its V2 model runner by default (config/vllm.py:519-574).
# ART 0.5.23's policy-span patch looks up the batch's request ids in vLLM's scheduler output after
# every execute_model (art_vllm_runtime/policy_spans.py:713-725, 1935-1946), and the V2 runner's
# memory-profiling dummy run schedules `_dummy_req_{i}` while its batch holds other ids
# (vllm/v1/worker/gpu/model_runner.py:505-565): a KeyError at every engine start (the eighth
# smoke). The V1 runner's dummy run never calls execute_model, and ART itself chooses V1 where
# it needs to (dedicated_server.py:849-857). Not a T4 matter: it holds on any GPU.
ART_SERVER_ENV = {"VLLM_USE_V2_MODEL_RUNNER": "0"}
DRIVER_LIBS = ("libcuda.so.1", "libnvidia-ml.so.1")
ART_DROPS = "/nvidia/"  # ART drops every inherited LD_LIBRARY_PATH entry containing this
ALIAS_ROOT = Path("/tmp/arl-driver-libs")


class DriverAliases(BaseModel):
    model_config = ConfigDict(frozen=True)

    driver_dirs: list[str]  # LD_LIBRARY_PATH entries that hold a driver library
    aliases: dict[str, str]  # alias -> driver directory, for those ART would drop
    ld_library_path: str  # the value ART then copies


def art_keeps(entry: str) -> bool:
    """Whether ART's runtime keeps an inherited LD_LIBRARY_PATH entry."""
    return ART_DROPS not in entry


def plan_driver_aliases(
    ld_library_path: str,
    alias_root: Path = ALIAS_ROOT,
    has_file: Callable[[Path], bool] = Path.exists,
) -> DriverAliases:
    """Which driver directories need an alias, and the LD_LIBRARY_PATH that results."""
    if not art_keeps(f"{alias_root}/"):
        raise ValueError(f"{alias_root} contains {ART_DROPS!r}: ART would drop the aliases too")
    entries = [entry for entry in ld_library_path.split(os.pathsep) if entry]
    driver_dirs = [e for e in entries if any(has_file(Path(e) / lib) for lib in DRIVER_LIBS)]
    # Once per directory: Kaggle's LD_LIBRARY_PATH lists /usr/local/nvidia/lib64 twice.
    hidden = list(dict.fromkeys(d for d in driver_dirs if not art_keeps(d)))
    aliases = {str(alias_root / f"driver-{i}"): d for i, d in enumerate(hidden)}
    return DriverAliases(
        driver_dirs=driver_dirs,
        aliases=aliases,
        ld_library_path=os.pathsep.join([*aliases, *entries]),
    )


def prepare_art_server_env(
    env: MutableMapping[str, str] | None = None, alias_root: Path = ALIAS_ROOT
) -> DriverAliases:
    """Everything ART's vLLM server must inherit from this process, set before ART starts
    anything: the driver aliases and ART_SERVER_ENV (overriding any value already there)."""
    env = os.environ if env is None else env
    drivers = apply_driver_aliases(env, alias_root)
    env.update(ART_SERVER_ENV)
    return drivers


def apply_driver_aliases(
    env: MutableMapping[str, str] | None = None, alias_root: Path = ALIAS_ROOT
) -> DriverAliases:
    """Create the aliases and set LD_LIBRARY_PATH in `env` (default: this process's)."""
    env = os.environ if env is None else env
    plan = plan_driver_aliases(env.get("LD_LIBRARY_PATH", ""), alias_root)
    for alias, target in plan.aliases.items():
        link = Path(alias)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target, target_is_directory=True)
    if plan.aliases:
        env["LD_LIBRARY_PATH"] = plan.ld_library_path
    return plan
