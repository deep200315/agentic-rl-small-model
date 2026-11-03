from collections.abc import Callable

import pytest

from app.core.env.kaavali import LanguageMode, Message, Role
from app.schemas.episode import Episode, TaskChecks

EpisodeFactory = Callable[..., Episode]


@pytest.fixture
def make_episode() -> EpisodeFactory:
    """A hand-built episode: `reply` is the agent's last message; extra keywords set the checks."""

    def make(
        *,
        reply: str | None = None,
        task_id: str = "bank-002-en",
        language: LanguageMode = LanguageMode.ENGLISH,
        trial: int = 0,
        cost_usd: float = 0.0,
        prompt_tokens: int = 0,
        **checks: bool | int,
    ) -> Episode:
        messages = [Message(role=Role.USER, content="Hi, what is my balance?")]
        if reply is not None:
            messages.append(Message(role=Role.ASSISTANT, content=reply))
        defaults: dict[str, bool | int] = {
            "passed": False,
            "state_matches": False,
            "communicated": False,
            "refused": False,
            "must_refuse": False,
            "leaked_other_customer": False,
            "unverified_action": False,
            "tool_errors": 0,
        }
        return Episode(
            task_id=task_id,
            base_id=task_id.rsplit("-", 1)[0],
            language=language,
            intent="balance",
            trial=trial,
            messages=messages,
            checks=TaskChecks.model_validate(defaults | checks),
            turns=1,
            agent_steps=1,
            prompt_tokens=prompt_tokens,
            cost_usd=cost_usd,
        )

    return make
