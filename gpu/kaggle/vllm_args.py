"""Check the exact vLLM arguments the Kaggle stages use with vLLM's own parser, without a GPU.

    python gpu/kaggle/vllm_args.py serve MODEL [FLAG ...]   the judge's `vllm serve` line
                                                             (stage.sh judge_args; judge venv)
    python gpu/kaggle/vllm_args.py art-engine-args           ART's engine arguments for GRPO, per
                                                             reward, as JSON (training venv, which
                                                             has no vLLM: ART runs its own)
    python gpu/kaggle/vllm_args.py engine MODEL JSON         those arguments through vLLM's
                                                             engine (ART's vLLM runtime venv)

Parsing and building the engine arguments catch a wrong flag, value or key. vLLM 0.25 builds
its CLI defaults through a DeviceConfig that must detect a device, which a CPU session has
none of ("Failed to infer device type", the second CPU check), so a stand-in CUDA platform
answers that one question; nothing here runs on a device. Building the model config also reads
MODEL's config.json (dtype, context length, quantization); if that needs more of a real
platform, it is reported as not checked instead of failing. Run by `stage.sh cpucheck`; GPU
host only (vLLM is not in this project's lock file).
"""

import json
import sys
from typing import Any


def parse_only_platform() -> None:
    """Make vLLM's current platform a CUDA stand-in, before anything reads it."""
    import vllm.platforms as platforms
    from vllm.platforms.interface import Platform, PlatformEnum

    current = getattr(platforms, "_current_platform", None)
    if current is not None and getattr(current, "device_type", ""):
        return  # a real device was found (a GPU host): leave it

    class ParseOnlyCuda(Platform):
        _enum = PlatformEnum.CUDA
        device_name = "cuda"
        device_type = "cuda"
        dispatch_key = "CUDA"
        ray_device_key = "GPU"
        dist_backend = "nccl"
        device_control_env_var = "CUDA_VISIBLE_DEVICES"

    platforms._current_platform = ParseOnlyCuda()
    from vllm.platforms import current_platform

    assert current_platform.device_type == "cuda", current_platform


def model_config(engine: Any) -> None:
    try:
        config = engine.create_model_config()
    except Exception as exc:  # reported, not hidden: some checks need a GPU platform
        print(f"  model config: NOT CHECKED on this machine ({type(exc).__name__}: {exc})")
        return
    print(
        f"  model config: dtype {config.dtype}, max_model_len {config.max_model_len}, "
        f"quantization {config.quantization}"
    )


def serve(model: str, flags: list[str]) -> None:
    parse_only_platform()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.cli_args import make_arg_parser

    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:  # older vLLM
        from vllm.utils import FlexibleArgumentParser  # type: ignore[no-redef]

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(["--model", model, *flags])
    engine = AsyncEngineArgs.from_cli_args(args)
    print(f"vllm serve {model} {' '.join(flags)}")
    print(
        f"  parsed: dtype {engine.dtype}, max_model_len {engine.max_model_len}, "
        f"gpu_memory_utilization {engine.gpu_memory_utilization}, "
        f"reasoning_parser {getattr(args, 'reasoning_parser', None)}, "
        f"chat template kwargs {getattr(args, 'default_chat_template_kwargs', None)}"
    )
    model_config(engine)


def art_engine_args() -> None:
    from app.core.train.art_grpo import internal_config
    from app.core.train.profiles import GPUProfile, grpo_config
    from app.schemas.reward import RewardKind

    print(
        json.dumps(
            {
                reward.value: internal_config(grpo_config(GPUProfile.KAGGLE_T4, reward))[
                    "engine_args"
                ]
                for reward in RewardKind
            }
        )
    )


def engine(model: str, by_reward: dict[str, dict[str, Any]]) -> None:
    parse_only_platform()
    from vllm.engine.arg_utils import AsyncEngineArgs

    for reward, engine_args in by_reward.items():
        built = AsyncEngineArgs(model=model, **engine_args)  # an unknown key is a TypeError
        print(f"ART engine args, {reward}: {engine_args}")
        model_config(built)


def main(argv: list[str]) -> None:
    if len(argv) >= 2 and argv[0] == "serve":
        serve(argv[1], argv[2:])
    elif argv == ["art-engine-args"]:
        art_engine_args()
        return  # stdout is the JSON alone
    elif len(argv) == 3 and argv[0] == "engine":
        engine(argv[1], json.loads(argv[2]))
    else:
        sys.exit(__doc__)
    print("vllm arguments ok")


if __name__ == "__main__":
    main(sys.argv[1:])
