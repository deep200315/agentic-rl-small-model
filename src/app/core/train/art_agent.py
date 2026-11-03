"""A Kaavali agent backed by an OpenAI-compatible server that keeps every raw Choice.

ART trains on the Choice objects its own vLLM server returned, so the GRPO rollout uses this
agent instead of Kaavali's OpenAICompatAgent. The prompt is built the same way (one leading
system message with the policy), so training and evaluation see identical conversations.
"""

import json
from collections.abc import Sequence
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


class ChatCompletions(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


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
    ) -> None:
        self.completions = completions
        self.name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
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
