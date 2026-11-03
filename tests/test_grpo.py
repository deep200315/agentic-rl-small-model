import pytest

from app.core.env.split import Split, split_tasks
from app.core.grpo.algo import Sample, SoftmaxTable, TableState, group_advantages, grpo_update
from app.core.grpo.toy import new_policy
from app.core.grpo.toy_trainer import ToyGRPOConfig, ToyRun, train_toy
from app.core.rewards.judge import KeywordJudge
from app.schemas.reward import RewardKind
from app.schemas.run import HackKind


def on_policy(policy: SoftmaxTable, state: str, action: int, advantage: float) -> Sample:
    logp = policy.logp(state, action)
    return Sample(state, action, advantage, old_logp=logp, ref_logp=logp)


def train(reward: RewardKind, steps: int = 15) -> ToyRun:
    config = ToyGRPOConfig(reward=reward, steps=steps, seed=0)
    return train_toy(config, split_tasks(Split.TRAIN), KeywordJudge(), f"test-{reward}")


def test_group_advantages_subtract_the_mean_and_divide_by_the_std() -> None:
    advantages = group_advantages([1.0, 0.0, 0.0, 1.0])  # mean 0.5, std 0.5
    assert advantages == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-5)


def test_group_advantages_without_scaling_only_subtract_the_mean() -> None:
    assert group_advantages([1.0, 0.0, 0.0, 0.2], scale=False) == pytest.approx(
        [0.7, -0.3, -0.3, -0.1]
    )


@pytest.mark.parametrize("scale", [True, False])
def test_group_advantages_of_equal_rewards_are_zero(scale: bool) -> None:
    advantages = group_advantages([0.7, 0.7, 0.7], scale=scale)
    assert advantages == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def test_update_raises_a_positive_and_lowers_a_negative_advantage_action() -> None:
    policy = SoftmaxTable(["up", "down"], ["a", "b", "c"])
    samples = [on_policy(policy, "up", 0, 1.0), on_policy(policy, "down", 1, -1.0)]
    grpo_update(policy, samples, lr=0.5, beta=0.0)
    assert policy.probs("up")[0] > 1 / 3
    assert policy.probs("down")[1] < 1 / 3


@pytest.mark.parametrize(
    ("advantage", "old_shift"), [(1.0, -1.0), (-1.0, 1.0)], ids=["positive", "negative"]
)
def test_a_sample_outside_the_clip_range_has_no_gradient(
    advantage: float, old_shift: float
) -> None:
    policy = SoftmaxTable(["s"], ["a", "b"])
    logp = policy.logp("s", 0)
    # ratio = e (> 1 + eps) for the positive case, 1 / e (< 1 - eps) for the negative one.
    sample = Sample("s", 0, advantage, old_logp=logp + old_shift, ref_logp=logp)
    stats = grpo_update(policy, [sample], lr=1.0, beta=0.0)
    assert stats.clip_fraction == 1.0
    assert policy.logits == {"s": [0.0, 0.0]}


def test_later_epochs_stop_once_the_ratio_passes_one_plus_eps() -> None:
    def updated(epochs: int) -> tuple[SoftmaxTable, float]:
        policy = SoftmaxTable(["s"], ["a", "b"])
        sample = on_policy(policy, "s", 0, 1.0)
        stats = grpo_update(policy, [sample], lr=0.1, clip_eps=0.2, beta=0.0, epochs=epochs)
        return policy, stats.clip_fraction

    ten, clipped = updated(10)
    fifty, _ = updated(50)
    ratio = ten.probs("s")[0] / 0.5
    assert 1.2 < ratio < 1.3
    assert clipped == 1.0
    assert fifty.logits == ten.logits


def test_kl_is_zero_when_policy_equals_reference_and_pulls_back_otherwise() -> None:
    policy = SoftmaxTable(["s"], ["a", "b"])
    policy.logits["s"] = [1.0, -1.0]
    same = [on_policy(policy, "s", a, 0.0) for a in (0, 1)]
    unchanged = policy.copy()
    assert grpo_update(unchanged, same, lr=1.0, beta=0.5).kl == 0.0
    assert unchanged.logits == policy.logits

    uniform = SoftmaxTable(["s"], ["a", "b"])
    drifted = [
        Sample("s", a, 0.0, old_logp=policy.logp("s", a), ref_logp=uniform.logp("s", a))
        for a in (0, 1)
    ]
    pulled = policy.copy()
    assert grpo_update(pulled, drifted, lr=1.0, beta=0.5).kl > 0.0
    assert 0.5 < pulled.probs("s")[0] < policy.probs("s")[0]


def test_softmax_table_round_trips_through_its_json_state() -> None:
    policy = new_policy()
    policy.logits["opening"] = [0.5, -1.0, 2.0, 0.0]
    snapshot = policy.dump()
    loaded = SoftmaxTable.load(TableState.model_validate_json(snapshot.model_dump_json()))
    assert (loaded.states, loaded.actions) == (policy.states, policy.actions)
    assert loaded.logits == policy.logits

    loaded.logits["opening"][0] = 9.0
    policy.logits["opening"][1] = 9.0
    assert snapshot.logits["opening"] == [0.5, -1.0, 2.0, 0.0]
    assert policy.logits["opening"][0] == 0.5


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
