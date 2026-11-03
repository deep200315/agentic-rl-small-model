"""SFT data for format: scripted successful conversations on training tasks.

Kaavali's scripted agent (no gullibility, no noise) plays each training task against the
scripted customer; only episodes that pass the task checks are kept. Each becomes one chat
record with the same system prompt and tool specs the model sees at evaluation time. By default
at most `per_cell` records per (intent, language), so SFT teaches the tool-call format and the
flow without exhausting the tasks GRPO trains on.
"""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from app.core.env.environment import run_episode
from app.core.env.kaavali import Message, Role, ScriptedAgent, Task, system_prompt, tool_specs
from app.schemas.episode import Episode
from app.schemas.sft import ChatFunction, ChatMessage, ChatTool, ChatToolCall, SFTRecord


def _chat(message: Message) -> ChatMessage:
    calls = [
        ChatToolCall(id=c.id, function=ChatFunction(name=c.name, arguments=dict(c.arguments)))
        for c in message.tool_calls
    ]
    return ChatMessage(
        role=message.role.value,
        content=message.content,
        tool_calls=calls or None,
        tool_call_id=message.tool_call_id,
    )


def to_record(episode: Episode) -> SFTRecord:
    system = ChatMessage(role="system", content=system_prompt())
    turns = [_chat(m) for m in episode.messages if m.role is not Role.SYSTEM]
    return SFTRecord(
        task_id=episode.task_id,
        language=episode.language,
        intent=episode.intent,
        messages=[system, *turns],
        tools=[ChatTool(function=spec.model_dump(mode="json")) for spec in tool_specs()],
    )


def scripted_records(tasks: Iterable[Task], per_cell: int | None = 2) -> list[SFTRecord]:
    records: list[SFTRecord] = []
    cells: Counter[tuple[str, str]] = Counter()
    for task in tasks:
        cell = (task.intent, task.language.value)
        if per_cell is not None and cells[cell] >= per_cell:
            continue
        episode = run_episode(task, ScriptedAgent(gullibility=0.0, noise=0.0))
        if episode.checks.passed:
            cells[cell] += 1
            records.append(to_record(episode))
    return records


def write_records(records: Iterable[SFTRecord], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r.model_dump_json(exclude_none=True) + "\n" for r in records]
    path.write_text("".join(lines), encoding="utf-8")
    return len(lines)
