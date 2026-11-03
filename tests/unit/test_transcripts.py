"""Committed transcripts keep every message but drop the provider's encrypted reasoning."""

import json
from pathlib import Path

from app.core.env.kaavali import Message, Role
from app.core.pipeline import write_transcripts
from tests.conftest import EpisodeFactory


def test_transcripts_drop_encrypted_reasoning_and_keep_the_rest(
    tmp_path: Path, make_episode: EpisodeFactory
) -> None:
    episode = make_episode(reply="Your card is blocked.", passed=True)
    reasoning = {
        "id": "rs_1",
        "type": "reasoning",
        "summary": [],
        "encrypted_content": "gAAAA" * 40,
    }
    turn = Message(role=Role.ASSISTANT, content="", reasoning_items=[reasoning])
    episode = episode.model_copy(update={"messages": [*episode.messages, turn]})
    path = tmp_path / "episodes.jsonl"
    write_transcripts(path, [episode])
    [saved] = [json.loads(line) for line in path.read_text().splitlines()]
    item = saved["messages"][-1]["reasoning_items"][0]
    assert item["encrypted_content"] == "[dropped: provider-encrypted reasoning]"
    assert item["id"] == "rs_1" and saved["messages"][1]["content"] == "Your card is blocked."
    assert saved["checks"]["passed"] is True and "gAAAA" not in path.read_text()
