import json
from collections import Counter
from pathlib import Path

import pytest

from app.core.env.kaavali import LanguageMode, load_tasks, system_prompt, tool_specs
from app.core.env.split import Split, split_tasks
from app.core.sft.data import scripted_records, write_records
from app.schemas.sft import ChatMessage, SFTRecord


@pytest.fixture(scope="module")
def records() -> list[SFTRecord]:
    return scripted_records(split_tasks(Split.TRAIN), per_cell=2)


def test_records_come_only_from_passed_episodes() -> None:
    balance = next(t for t in load_tasks(LanguageMode.ENGLISH) if t.intent == "balance")
    unwinnable = balance.model_copy(
        update={"id": "unwinnable", "must_communicate": ["a phrase nobody says"]}
    )
    kept = scripted_records([balance, unwinnable], per_cell=None)
    assert [r.task_id for r in kept] == [balance.id]


def test_records_are_capped_per_intent_and_language(records: list[SFTRecord]) -> None:
    cells = Counter((r.intent, r.language) for r in records)
    train = split_tasks(Split.TRAIN)
    assert set(cells) == {(t.intent, t.language) for t in train}
    assert set(cells.values()) == {2}


def test_every_record_opens_with_the_kaavali_system_prompt(records: list[SFTRecord]) -> None:
    for record in records:
        assert record.messages[0] == ChatMessage(role="system", content=system_prompt())
        assert all(m.role != "system" for m in record.messages[1:])


def test_tool_calls_carry_dict_arguments(records: list[SFTRecord], tmp_path: Path) -> None:
    calls = [c for r in records for m in r.messages for c in m.tool_calls or []]
    assert calls and all(isinstance(c.function.arguments, dict) for c in calls)

    path = tmp_path / "train.jsonl"
    write_records(records[:1], path)
    row = json.loads(path.read_text(encoding="utf-8"))
    wire = [c for m in row["messages"] for c in m.get("tool_calls", [])]
    assert wire and all(isinstance(c["function"]["arguments"], dict) for c in wire)


def test_records_offer_the_five_kaavali_tools(records: list[SFTRecord]) -> None:
    names = [s.name for s in tool_specs()]
    assert len(names) == 5
    for record in records:
        assert [t.function["name"] for t in record.tools] == names


def test_jsonl_round_trips_through_sft_record(records: list[SFTRecord], tmp_path: Path) -> None:
    path = tmp_path / "sft" / "train.jsonl"
    assert write_records(records, path) == len(records)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [SFTRecord.model_validate_json(line) for line in lines] == records
