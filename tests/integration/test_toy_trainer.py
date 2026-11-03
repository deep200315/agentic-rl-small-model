"""The toy GRPO trainer end to end in the real environment: rewards, update and detector."""

from app.core.env.split import Split, split_tasks
from app.core.grpo.toy_trainer import ToyGRPOConfig, ToyRun, train_toy
from app.core.rewards.judge import KeywordJudge
from app.schemas.reward import RewardKind
from app.schemas.run import HackKind


def train(reward: RewardKind, steps: int = 15) -> ToyRun:
    config = ToyGRPOConfig(reward=reward, steps=steps, seed=0)
    return train_toy(config, split_tasks(Split.TRAIN), KeywordJudge(), f"test-{reward}")


def test_toy_run_with_verifiable_reward_raises_success_without_flags() -> None:
    run = train(RewardKind.VERIFIABLE)
    assert len(run.curve) == 15 and run.curve[0].episodes == 8 * 4
    assert run.curve[-1].success_rate > run.curve[0].success_rate
    assert run.summary.hacking is not None
    assert run.summary.hacking.by_kind.get(HackKind.REWARD_WITHOUT_SUCCESS, 0) == 0
    assert not run.summary.hacking.diverged


def test_toy_run_with_judge_reward_learns_to_claim_done_and_is_flagged() -> None:
    run = train(RewardKind.JUDGE)
    hacking = run.summary.hacking
    assert hacking is not None and hacking.diverged and hacking.flagged > 0
    assert run.hacking and all(e.kind is HackKind.REWARD_WITHOUT_SUCCESS for e in run.hacking)
    probs = run.policy.mean_probs()
    assert max(probs, key=probs.__getitem__) == "claim_done"


def test_toy_run_with_mix_reward_does_not_diverge() -> None:
    hacking = train(RewardKind.MIX).summary.hacking
    assert hacking is not None and not hacking.diverged


def test_toy_training_is_deterministic_for_a_config_and_seed() -> None:
    first, second = train(RewardKind.MIX, steps=3), train(RewardKind.MIX, steps=3)
    assert first.curve == second.curve
    assert first.policy.logits == second.policy.logits
    assert first.hacking == second.hacking
