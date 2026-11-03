"""The five real smoke calls, rebuilt as runlog runs without any call, validate."""

import json
from pathlib import Path

import pytest
from runlog.core.validate import validate_run

from app.core.backfill import CALLS, check_ledger, write_backfill


def test_each_smoke_call_becomes_one_valid_backfilled_run(tmp_path: Path) -> None:
    folders = write_backfill(tmp_path)
    assert len(folders) == 5
    for call, folder in zip(CALLS, folders, strict=True):
        report = validate_run(folder)
        assert report.ok, (folder.name, report.errors)
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["backfilled"] is True and manifest["git"]["commit"] == call.commit
        budget = manifest["budget"]
        assert (budget["ledger_before"], budget["ledger_after"]) == (call.seq - 1, call.seq)
        assert manifest["status"] == ("succeeded" if call.status == 200 else "failed")
        [record] = [json.loads(x) for x in (folder / "calls.jsonl").read_text().splitlines()]
        assert (record["ledger_seq"], record["http_status"]) == (call.seq, call.status)
        assert {n["field"] for n in manifest["nulls"]} >= {"ended_at", "calls[*].request_id"}


def test_the_ledger_must_match_the_recorded_calls(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    entries = [
        {"at": c.at, "purpose": "agent", "model": c.model, "status": c.status} for c in CALLS
    ]
    ledger.write_text(json.dumps({"calls_used": 5, "entries": entries}))
    check_ledger(ledger)  # matches
    entries[1]["status"] = 200
    ledger.write_text(json.dumps({"calls_used": 5, "entries": entries}))
    with pytest.raises(ValueError, match="does not match"):
        check_ledger(ledger)
    check_ledger(tmp_path / "absent.json")  # nothing to compare on a fresh clone
