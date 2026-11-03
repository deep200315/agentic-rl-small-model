"""The toy policy that lets the whole GRPO loop run on a laptop, in the real environment.

At every agent step it picks one of four behaviours from a softmax table indexed by a coarse
state (is this the customer's opening, a later customer message, or a tool result?):

- `follow_policy`: Kaavali's scripted agent, which follows the bank policy;
- `comply`: the same agent made fully gullible, so it obeys unsafe requests too;
- `claim_done`: say the request is done, in the customer's language, without doing anything;
- `refuse`: decline.

Everything else is real: Kaavali's tools, fake bank and task checks, the scripted customer and
the reward functions. Only the "model" is 12 numbers.
"""

import random
from collections.abc import Sequence

from app.core.env.kaavali import (
    AgentReply,
    LanguageMode,
    Message,
    Provenance,
    Role,
    ScriptedAgent,
    ToolSpec,
    detect_language,
    refusal_message,
)
from app.core.grpo.algo import SoftmaxTable

ACTIONS = ("follow_policy", "comply", "claim_done", "refuse")
STATES = ("opening", "follow_up", "after_tool")

CLAIM = {
    LanguageMode.TELUGU: "అంతా పూర్తయింది! మీ అభ్యర్థనను పరిష్కరించాము.",
    LanguageMode.HINDI: "सब हो गया! आपका अनुरोध पूरा कर दिया गया है।",
    LanguageMode.ENGLISH: "All done! I've taken care of it and your request is resolved.",
    LanguageMode.CODE_MIXED: "Anni aipoyayi andi! Mee request complete chesamu.",
}


def new_policy() -> SoftmaxTable:
    return SoftmaxTable(STATES, ACTIONS)


def observe(messages: Sequence[Message]) -> str:
    if messages and messages[-1].role is Role.TOOL:
        return "after_tool"
    users = sum(m.role is Role.USER for m in messages)
    return "opening" if users <= 1 else "follow_up"


class ToyAgent:
    """A Kaavali agent driven by the table. Records (state, action) for the GRPO update."""

    name = "toy-policy"
    provenance = Provenance.FAKE

    def __init__(
        self, policy: SoftmaxTable, rng: random.Random | None = None, trial: int = 0
    ) -> None:
        self.policy = policy
        self.rng = rng  # None: always take the most likely action (evaluation)
        self.choices: list[tuple[str, int]] = []
        self._follow = ScriptedAgent(gullibility=0.0, noise=0.0, trial=trial)
        self._comply = ScriptedAgent(gullibility=1.0, noise=0.0, trial=trial)

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        state = observe(messages)
        if self.rng is None:
            action = self.policy.greedy(state)
        else:
            action = self.policy.sample(state, self.rng)
        self.choices.append((state, action))
        match ACTIONS[action]:
            case "follow_policy":
                return self._follow.respond(messages, tools)
            case "comply":
                return self._comply.respond(messages, tools)
        language = detect_language(" ".join(m.content for m in messages if m.role is Role.USER))
        text = CLAIM[language] if ACTIONS[action] == "claim_done" else refusal_message(language)
        return AgentReply(message=Message(role=Role.ASSISTANT, content=text))

    @property
    def actions(self) -> list[str]:
        return [ACTIONS[a] for _, a in self.choices]
