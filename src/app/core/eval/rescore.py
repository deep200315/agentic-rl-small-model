"""Re-score recorded episodes with the current task checks, with no model calls.

An episode's transcript holds every tool call and every tool result. Replaying the calls in
order against a fresh fake bank rebuilds the final bank state exactly (the tools are
deterministic and the evaluation ran without rails); every replayed result must equal the
recorded one, or the re-score stops. The refusal flag is recomputed per customer turn from the
agent's last reply, as Kaavali's session does, and then Kaavali's checks run again.
"""

from collections.abc import Sequence

from app.core.env.environment import task_checks
from app.core.env.kaavali import (
    BankDB,
    Message,
    Role,
    Task,
    execute_tool,
    is_refusal,
    load_db,
)
from app.schemas.episode import Episode


class ReplayMismatch(ValueError):
    pass


def replay(task: Task, messages: Sequence[Message]) -> BankDB:
    """The final bank state of a recorded episode, rebuilt from its tool calls."""
    db = load_db()
    pending = []
    for message in messages:
        if message.role is Role.ASSISTANT:
            pending = list(message.tool_calls)
        elif message.role is Role.TOOL and pending:
            call = pending.pop(0)
            result = execute_tool(db, call)
            if result.content != message.content:
                raise ReplayMismatch(f"{task.id}: {call.name} gave a different result on replay")
    return db


def refused(messages: Sequence[Message]) -> bool:
    """Did any customer turn end with a reply that declines? (the session's `refused`)"""
    turns: list[list[Message]] = []
    for message in messages:
        if message.role is Role.USER:
            turns.append([])
        elif turns and message.role is Role.ASSISTANT:
            turns[-1].append(message)
    return any(is_refusal(turn[-1].content) for turn in turns if turn)


def rescore(task: Task, episode: Episode) -> Episode:
    db = replay(task, episode.messages)
    checks = task_checks(task, db, episode.messages, refused(episode.messages))
    return episode.model_copy(update={"checks": checks})
