"""`arl eval-gate` end to end on the committed results: it passes, and a broken bound fails it."""

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from app.cli import app

PROJECT = Path(__file__).parents[2]


def test_the_gate_fails_on_a_bound_the_committed_results_do_not_meet(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT / "evals" / "thresholds.yaml").read_text())
    for key in ("frontier_source", "scripted_source", "toy_policy_source"):
        raw[key] = str(PROJECT / raw[key])
    raw["toy_sources"] = {k: str(PROJECT / v) for k, v in raw["toy_sources"].items()}
    raw["metrics"]["offline.scripted.resolved"] = {"min": 96}  # the committed eval has 95
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "thresholds.yaml").write_text(yaml.safe_dump(raw))
    report = tmp_path / "gate.json"

    result = CliRunner().invoke(
        app, ["eval-gate", "--thresholds", str(evals / "thresholds.yaml"), "--report", str(report)]
    )

    assert result.exit_code == 1, result.output
    assert "offline.scripted.resolved = 95.0 is below its minimum 96" in result.output
    gate = json.loads(report.read_text())
    assert gate["failures"] == ["offline.scripted.resolved = 95.0 is below its minimum 96.0"]
    assert gate["values"]["frontier.rescored.resolved"] == 120.0
    assert gate["checker"].startswith("kaavali ")
