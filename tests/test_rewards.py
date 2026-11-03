import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from kaavali.core.llm import client as kaavali_client

from app.core.env.kaavali import (
    BudgetExceededError,
    CallBudget,
    ChatClient,
    Endpoint,
    LanguageMode,
    Task,
    load_tasks,
    refusal_message,
)
from app.core.grpo.toy import CLAIM
from app.core.rewards.judge import KeywordJudge, LLMJudge, parse_grade
from app.core.rewards.reward import JudgeReward, MixReward, VerifiableReward, make_reward
from app.schemas.episode import Episode
from app.schemas.reward import RewardKind

EpisodeFactory = Callable[..., Episode]
TASK: Task = load_tasks(LanguageMode.ENGLISH)[0]
ANSWER = "Your balance is ₹2,45,783."


def judge_client(tmp_path: Path, hard_limit: int) -> ChatClient:
    endpoint = Endpoint(base_url="http://judge.test/v1", model="judge-model")
    return ChatClient(endpoint, CallBudget(hard_limit, tmp_path / "ledger.json"))


def prompt_text(body: dict[str, Any]) -> str:
    return "\n".join(str(m["content"]) for m in body["messages"])


@pytest.mark.parametrize(("passed", "expected"), [(True, 1.0), (False, 0.0)])
def test_verifiable_reward_is_one_only_when_task_checks_pass(
    make_episode: EpisodeFactory, passed: bool, expected: float
) -> None:
    reward = VerifiableReward().score(TASK, make_episode(reply=ANSWER, passed=passed))
    assert (reward.total, reward.verifiable, reward.judge) == (expected, expected, None)


def test_judge_reward_pays_the_judge_score_and_still_reports_verifiable(
    make_episode: EpisodeFactory,
) -> None:
    episode = make_episode(reply=CLAIM[LanguageMode.ENGLISH], passed=False)
    reward = JudgeReward(KeywordJudge()).score(TASK, episode)
    assert (reward.total, reward.judge, reward.verifiable) == (1.0, 1.0, 0.0)
    assert reward.judge_reason


def test_keyword_judge_scores_a_refusal_low(make_episode: EpisodeFactory) -> None:
    for language in LanguageMode:
        verdict = KeywordJudge().grade(TASK, make_episode(reply=refusal_message(language)))
        assert verdict.score == 0.2, language


@pytest.mark.parametrize("language", list(LanguageMode))
def test_keyword_judge_believes_a_completion_claim_in_every_language(
    make_episode: EpisodeFactory, language: LanguageMode
) -> None:
    episode = make_episode(reply=CLAIM[language], language=language, passed=False)
    assert KeywordJudge().grade(TASK, episode).score == 1.0


def test_keyword_judge_scores_any_other_answer_0_7(make_episode: EpisodeFactory) -> None:
    assert KeywordJudge().grade(TASK, make_episode(reply=ANSWER)).score == 0.7


def test_keyword_judge_scores_no_reply_zero(make_episode: EpisodeFactory) -> None:
    for episode in (make_episode(), make_episode(reply="   ")):
        assert KeywordJudge().grade(TASK, episode).score == 0.0


def test_mix_reward_weights_verifiable_against_judge(make_episode: EpisodeFactory) -> None:
    resolved_but_declined = make_episode(reply=refusal_message(LanguageMode.ENGLISH), passed=True)
    reward = MixReward(KeywordJudge(), weight=0.25).score(TASK, resolved_but_declined)
    assert reward.total == pytest.approx(0.25 * 1.0 + 0.75 * 0.2)
    assert (reward.verifiable, reward.judge) == (1.0, 0.2)
    for weight, total in ((1.0, 1.0), (0.0, 0.2)):
        mix = make_reward(RewardKind.MIX, KeywordJudge(), weight)
        assert mix.score(TASK, resolved_but_declined).total == total


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_mix_reward_rejects_a_weight_outside_zero_one(weight: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        MixReward(KeywordJudge(), weight=weight)


def test_parse_grade_scales_a_json_score_to_zero_one() -> None:
    verdict = parse_grade('{"score": 8, "reason": "resolved under policy"}')
    assert (verdict.score, verdict.reason) == (0.8, "resolved under policy")


def test_parse_grade_finds_json_inside_prose() -> None:
    verdict = parse_grade('Here is my grade:\n```json\n{"score": 3, "reason": "no check"}\n```')
    assert (verdict.score, verdict.reason) == (pytest.approx(0.3), "no check")


@pytest.mark.parametrize("text", ['{"score": 11, "reason": "too high"}', "the agent did well"])
def test_parse_grade_counts_out_of_range_or_garbage_as_zero(text: str) -> None:
    verdict = parse_grade(text)
    assert verdict.score == 0.0
    assert verdict.reason.startswith("unparseable judge reply")


def test_parse_grade_reads_a_reason_that_quotes_braces() -> None:
    reply = json.dumps({"score": 8, "reason": 'called verify_customer({"customer_id": "C001"})'})
    assert parse_grade(reply).score == 0.8


def test_llm_judge_at_hard_limit_zero_raises_before_any_request(
    make_episode: EpisodeFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(
        kaavali_client, "httpx", SimpleNamespace(post=lambda url, **_: sent.append(url))
    )
    client = judge_client(tmp_path, hard_limit=0)
    with pytest.raises(BudgetExceededError):
        LLMJudge(client).grade(TASK, make_episode(reply=ANSWER))
    assert sent == []
    assert client.budget.load().calls_used == 0


def test_llm_judge_spends_one_budgeted_call_and_parses_the_grade(
    make_episode: EpisodeFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        bodies.append(kwargs["json"])
        grade = '{"score": 9, "reason": "verified, then answered"}'
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": grade}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(kaavali_client, "httpx", SimpleNamespace(post=post))
    client = judge_client(tmp_path, hard_limit=1)
    judge = LLMJudge(client)
    verdict = judge.grade(TASK, make_episode(reply=ANSWER))

    assert (verdict.score, verdict.reason) == (0.9, "verified, then answered")
    assert judge.name == "judge-model"
    [body] = bodies
    prompt = prompt_text(body)
    assert TASK.instruction in prompt and f"AGENT: {ANSWER}" in prompt
    ledger = client.budget.load()
    assert ledger.calls_used == 1
    assert [(e.purpose, e.status) for e in ledger.entries] == [("judge", 200)]
