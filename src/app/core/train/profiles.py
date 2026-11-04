"""Training settings per GPU host, so nothing assumes one big bf16 card.

- `a100`: one A100/H100 80 GB on vast.ai. bf16, a LoRA on the 16-bit model, ART's rollout
  server sharing the GPU with training and with the judge.
- `kaggle-t4`: Kaggle's free 2x T4 16 GB (sm_75: fp16 only). An Unsloth 4-bit base with a LoRA
  in fp16. SFT: one conversation per micro-batch, 16 accumulated (the same 16 per step), capped
  at 3,072 tokens (the longest of the 280 training conversations is 2,644 with Qwen3's
  tokenizer), stopped after step 1 above 13 GiB. GRPO: 4,096-token context, with ART's vLLM in
  eager mode (no torch.compile or CUDA graphs: the compile path cannot start on the T4). The
  verifiable run puts the rollout server on the second T4 (dedicated); the judge and mix runs
  keep training and rollouts on the first T4 (shared) and serve the judge on the second.
"""

from enum import StrEnum
from typing import Any

from app.core.train.art_grpo import ArtGRPOConfig
from app.core.train.sft import SFTRunConfig
from app.schemas.reward import RewardKind


class GPUProfile(StrEnum):
    A100 = "a100"
    KAGGLE_T4 = "kaggle-t4"


def sft_config(profile: GPUProfile, **overrides: Any) -> SFTRunConfig:
    defaults: dict[str, Any] = {}
    if profile is GPUProfile.KAGGLE_T4:
        defaults = {
            "load_in_4bit": True,
            "precision": "fp16",
            "batch_size": 1,
            "grad_accum": 16,
            "max_length": 3072,
            "memory_limit_gib": 13.0,
        }
    return SFTRunConfig(**(defaults | overrides))


def grpo_config(profile: GPUProfile, reward: RewardKind, **overrides: Any) -> ArtGRPOConfig:
    defaults: dict[str, Any] = {}
    if profile is GPUProfile.KAGGLE_T4:
        # Eager vLLM: the compile path cannot start on the T4 (see ArtGRPOConfig.enforce_eager).
        defaults = {
            "load_in_4bit": True,
            "max_seq_length": 4096,
            "precision": "fp16",
            "enforce_eager": True,
        }
        if reward is RewardKind.VERIFIABLE:  # no judge: the second T4 serves rollouts
            defaults |= {"gpu_mode": "dedicated", "gpu_memory_utilization": 0.80}
        else:  # the judge takes the second T4
            defaults |= {"gpu_mode": "shared", "gpu_memory_utilization": 0.55}
    return ArtGRPOConfig(reward=reward, **(defaults | overrides))
