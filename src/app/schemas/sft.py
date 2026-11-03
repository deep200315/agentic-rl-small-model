"""SFT records: one scripted successful conversation in OpenAI / Hugging Face chat format."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from app.core.env.kaavali import LanguageMode


class ChatFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    # A dict, as Hugging Face chat templates expect (OpenAI's wire format uses a JSON string).
    arguments: dict[str, JsonValue]


class ChatToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    type: Literal["function"] = "function"
    function: ChatFunction


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ChatToolCall] | None = None
    tool_call_id: str | None = None


class ChatTool(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["function"] = "function"
    function: dict[str, JsonValue]


class SFTRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    language: LanguageMode
    intent: str
    messages: list[ChatMessage]
    tools: list[ChatTool]
