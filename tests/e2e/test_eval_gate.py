"""`arl eval-gate` end to end: it refuses an unpinned or dirty Kaavali, and a broken bound fails it.

`make eval-gate` scores with a clean clone of the pinned Kaavali commit (evals/gate.sh). These
tests run in process against the development checkout instead, so they stand in a clean pinned
checkout where the gate asks for one, and assert nothing that depends on Kaavali's checks.
"""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from app.cli import app
from app.core.env.kaavali import GitCheckout
from app.core.eval import gate

PROJECT = Path(__file__).parents[2]


def thresholds_copy(tmp_path: Path, **metrics: dict[str, float]) -> tuple[Path, str]:
    """The committed thresholds with absolute source paths and extra bounds; returns the pin."""
    raw = yaml.safe_load((PROJECT / "evals" / "thresholds.yaml").read_text())
    for key in ("frontier_source", "scripted_source", "toy_policy_source"):
        raw[key] = str(PROJECT / raw[key])
    raw["toy_sources"] = {k: str(PROJECT / v) for k, v in raw["toy_sources"].items()}
    raw["metrics"] |= metrics
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "thresholds.yaml").write_text(yaml.safe_dump(raw))
    return evals / "thresholds.yaml", raw["kaavali_commit"]


def use_kaavali(monkeypatch: pytest.MonkeyPatch, commit: str, changed: list[str]) -> None:
    checkout = GitCheckout(root=Path("/kaavali"), commit=commit, changed=changed)
    monkeypatch.setattr(gate, "kaavali_checkout", lambda: checkout)


def test_the_gate_fails_on_a_bound_no_result_can_meet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thresholds, pin = thresholds_copy(
        tmp_path,
        **{"offline.scripted.resolved": {"min": 121}},  # 120 episodes at most
    )
    use_kaavali(monkeypatch, pin, [])
    report = tmp_path / "gate.json"

    result = CliRunner().invoke(
        app, ["eval-gate", "--thresholds", str(thresholds), "--report", str(report)]
    )

    assert result.exit_code == 1, result.output
    assert "eval gate FAILED" in result.output
    gate_report = json.loads(report.read_text())
    assert any(
        f.startswith("offline.scripted.resolved = ") and f.endswith("below its minimum 121.0")
        for f in gate_report["failures"]
    )
    assert gate_report["kaavali"]["commit"] == pin


@pytest.mark.parametrize(
    ("commit", "changed", "message"),
    [
        ("0" * 40, [], "is at 0000000, but the gate is pinned to"),
        (None, [" M src/kaavali/core/domain/language.py"], "has uncommitted changes"),
    ],
)
def test_the_gate_refuses_a_kaavali_that_is_not_the_clean_pinned_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit: str | None,
    changed: list[str],
    message: str,
) -> None:
    thresholds, pin = thresholds_copy(tmp_path)
    use_kaavali(monkeypatch, commit or pin, changed)

    result = CliRunner().invoke(app, ["eval-gate", "--thresholds", str(thresholds)])

    assert result.exit_code == 1
    assert "eval gate cannot run" in result.output and message in result.output
    assert "make eval-gate" in result.output
