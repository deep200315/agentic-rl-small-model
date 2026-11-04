"""A Kaavali agent backed by an OpenAI-compatible server that keeps every raw Choice.

ART trains on the Choice objects its own vLLM server returned, so the GRPO rollout uses this
agent instead of Kaavali's OpenAICompatAgent. The prompt is built the same way (one leading
system message with the policy), so training and evaluation see identical conversations.

Those Choices must come through ART's own client (`LoopCompletions`): ART 0.5.23 asks vLLM for
token ids (`return_token_ids`, art/model.py:724-731) and its client wrapper copies them onto
each Choice with the completion count and its policy-token spans (model.py:109-196). ART's
tokenizer refuses a Choice without them (preprocessing/tokenize.py:705-709,
vllm_tokens.py:45-58). The eleventh smoke's rollouts used a plain OpenAI client and failed there.
"""

import asyncio
import json
from collections.abc import Awaitable, Sequence
from typing import Any, Protocol

from app.core.env.kaavali import (
    AgentReply,
    Message,
    Provenance,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
    system_prompt,
)
from app.schemas.episode import Episode

TOKEN_ID_FIELDS = ("prompt_token_ids", "token_ids")  # what ART's tokenizer reads off a Choice


class ChatCompletions(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class AsyncChatCompletions(Protocol):
    def create(self, **kwargs: Any) -> Awaitable[Any]: ...


class LoopCompletions:
    """ART's async client, called from an episode's worker thread.

    Kaavali's environment is synchronous and runs in threads; ART's client belongs to the event
    loop. Each request is handed to that loop and waited for here. Those threads must not come
    from the loop's default pool, which the client itself needs (art_grpo.episode_pool)."""

    def __init__(self, completions: AsyncChatCompletions, loop: asyncio.AbstractEventLoop) -> None:
        self.completions = completions
        self.loop = loop

    def create(self, **kwargs: Any) -> Any:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            raise RuntimeError("LoopCompletions called on its own event loop: a deadlock")
        return asyncio.run_coroutine_threadsafe(self._create(kwargs), self.loop).result()

    async def _create(self, kwargs: dict[str, Any]) -> Any:
        return await self.completions.create(**kwargs)


def has_token_ids(choice: Any) -> bool:
    """Whether a Choice carries the token ids ART trains on."""
    extra = getattr(choice, "model_extra", None) or {}
    return all(isinstance(extra.get(field), list) for field in TOKEN_ID_FIELDS)


def to_openai(message: Message) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role.value, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in message.tool_calls
        ]
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    return wire


def openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": t.model_dump(mode="json")} for t in tools]


def _arguments(raw: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return {"_unparsed": str(raw)}
    return parsed if isinstance(parsed, dict) else {"_unparsed": str(raw)}


def from_choice(choice: Any) -> Message:
    calls = [
        ToolCall(
            id=str(c.id),
            name=str(c.function.name),
            arguments=_arguments(c.function.arguments),
        )
        for c in choice.message.tool_calls or []
    ]
    return Message(role=Role.ASSISTANT, content=choice.message.content or "", tool_calls=calls)


class RecordingAgent:
    provenance = Provenance.REAL

    def __init__(
        self,
        completions: ChatCompletions,
        model: str,
        *,
        temperature: float = 1.0,
        max_tokens: int = 512,
        require_token_ids: bool = False,
    ) -> None:
        self.completions = completions
        self.name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.require_token_ids = require_token_ids  # fail at the first reply, not in ART's train
        self.choices: list[Any] = []

    def respond(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AgentReply:
        context = [m.content for m in messages if m.role is Role.SYSTEM]
        system = Message(role=Role.SYSTEM, content="\n\n".join([system_prompt(), *context]))
        conversation = [system, *(m for m in messages if m.role is not Role.SYSTEM)]
        response = self.completions.create(
            model=self.name,
            messages=[to_openai(m) for m in conversation],
            tools=openai_tools(tools),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            logprobs=True,
        )
        choice = response.choices[0]
        if self.require_token_ids and not has_token_ids(choice):
            raise RuntimeError(
                f"the rollout server's reply has no {' or '.join(TOKEN_ID_FIELDS)}, which ART "
                "trains on: use ART's own client (model.openai_client()) for rollouts"
            )
        self.choices.append(choice)
        usage = getattr(response, "usage", None)
        return AgentReply(
            message=from_choice(choice),
            usage=Usage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
        )


def messages_and_choices(episode: Episode, choices: Sequence[Any]) -> list[Any]:
    """The episode as ART wants it: plain dicts, with each assistant turn as its raw Choice."""
    if sum(m.role is Role.ASSISTANT for m in episode.messages) != len(choices):
        raise ValueError("one recorded choice per assistant message expected")
    out: list[Any] = [{"role": "system", "content": system_prompt()}]
    pending = iter(choices)
    for m in episode.messages:
        if m.role is Role.ASSISTANT:
            out.append(next(pending))
        elif m.role is not Role.SYSTEM:
            out.append(to_openai(m))
    return out
