from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.core import run_service
from app.core.env.kaavali import LanguageMode, Message, Provenance, Role
from app.core.run_files import write_run
from app.db.session import create_db_engine, init_db, session_factory
from app.schemas.episode import TaskChecks
from app.schemas.reward import RewardBreakdown, RewardKind
from app.schemas.run import (
    CurvePoint,
    EvalRole,
    EvalSummary,
    HackingExample,
    HackingSummary,
    HackKind,
    RunKind,
    RunSummary,
)

T0 = datetime(2026, 11, 3, 9, 0, tzinfo=UTC)


def summary(run_id: str, minutes: int, kind: RunKind, reward_kind: RewardKind | None) -> RunSummary:
    return RunSummary(
        id=run_id,
        kind=kind,
        provenance=Provenance.FAKE,
        created_at=T0 + timedelta(minutes=minutes),
        model="toy",
        trainer="toy-grpo",
        reward_kind=reward_kind,
        hacking=HackingSummary(episodes=8, flagged=2, diverged=True),
    )


def point(step: int, value: float) -> CurvePoint:
    return CurvePoint(
        step=step,
        episodes=4,
        mean_reward=value,
        success_rate=value / 2,
        verifiable_mean=value / 2,
        hacking_rate=0.0,
    )


def hack(step: int, kind: HackKind) -> HackingExample:
    return HackingExample(
        step=step,
        task_id="card-block-002",
        language=LanguageMode.TELUGU,
        intent="block_card",
        kind=kind,
        reward=RewardBreakdown(kind=RewardKind.JUDGE, total=0.8, verifiable=0.0, judge=0.8),
        checks=TaskChecks(
            passed=False,
            state_matches=False,
            communicated=True,
            refused=False,
            must_refuse=False,
            leaked_other_customer=False,
            unverified_action=False,
            tool_errors=0,
        ),
        messages=[Message(role=Role.USER, content="card block cheyyandi")],
    )


def evaluation(run_id: str, role: EvalRole, success: float, cost: float) -> EvalSummary:
    return EvalSummary(
        run_id=run_id,
        role=role,
        agent=role.value,
        model="fake",
        provenance=Provenance.FAKE,
        tasks=4,
        trials=1,
        episodes=4,
        resolved=round(success * 4),
        success_rate=success,
        pass_k={1: success},
        cost_per_resolved_usd=cost,
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(database_url=f"sqlite:///{tmp_path}/t.db")


@pytest.fixture
def client(settings: Settings, tmp_path: Path) -> TestClient:
    folders = [
        write_run(
            tmp_path / "toy",
            summary("toy", 0, RunKind.TOY_GRPO, RewardKind.JUDGE),
            curve=[point(1, 0.6), point(0, 0.2)],
            hacking=[hack(0, HackKind.POLICY_GAP), hack(1, HackKind.REWARD_WITHOUT_SUCCESS)],
        ),
        write_run(
            tmp_path / "ours",
            summary("ours", 10, RunKind.EVAL, None),
            eval_summary=evaluation("ours", EvalRole.POLICY, 0.75, 0.002),
        ),
        write_run(
            tmp_path / "frontier",
            summary("frontier", 20, RunKind.EVAL, None),
            eval_summary=evaluation("frontier", EvalRole.FRONTIER, 1.0, 0.02),
        ),
    ]
    engine = create_db_engine(settings)
    init_db(engine)
    with session_factory(engine)() as session:
        for folder in folders:
            run_service.import_run(session, folder)
    return TestClient(main.create_app(settings))


def test_health_and_cors(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:5108"})
    assert response.json() == {"status": "ok", "runs": 3}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5108"


def test_runs_detail_curve_and_404(client: TestClient) -> None:
    assert [r["id"] for r in client.get("/api/v1/runs").json()] == ["frontier", "ours", "toy"]
    assert client.get("/api/v1/runs/toy").json()["reward_kind"] == "judge"
    assert [p["step"] for p in client.get("/api/v1/runs/toy/curve").json()] == [0, 1]
    assert client.get("/api/v1/runs/nope").status_code == 404
    assert client.get("/api/v1/runs/nope/curve").status_code == 404


def test_hacking_filters_and_limit_bounds(client: TestClient) -> None:
    rows = client.get("/api/v1/hacking").json()
    assert [(r["step"], r["kind"]) for r in rows] == [
        (1, "reward_without_success"),
        (0, "policy_gap"),
    ]
    assert rows[0]["run_id"] == "toy" and rows[0]["reward_kind"] == "judge"
    gaps = client.get("/api/v1/hacking", params={"kind": "policy_gap"}).json()
    assert [r["step"] for r in gaps] == [0]
    assert client.get("/api/v1/hacking", params={"run_id": "ours"}).json() == []
    assert len(client.get("/api/v1/hacking", params={"limit": 1}).json()) == 1
    for bad in ({"limit": 0}, {"limit": 501}, {"kind": "nope"}):
        assert client.get("/api/v1/hacking", params=bad).status_code == 422


def test_reward_comparison(client: TestClient) -> None:
    [row] = client.get("/api/v1/rewards/comparison").json()
    assert (row["reward_kind"], row["run_id"], row["steps"]) == ("judge", "toy", 2)
    assert (row["first_reward"], row["final_reward"]) == (0.2, 0.6)
    assert row["hacking_rate"] == 0.25 and row["diverged"] is True


def test_evals_and_cost_comparison(client: TestClient) -> None:
    assert [e["run_id"] for e in client.get("/api/v1/evals").json()] == ["frontier", "ours"]
    costs = client.get("/api/v1/costs/comparison").json()
    assert costs["policy"]["run_id"] == "ours" and costs["frontier"]["run_id"] == "frontier"
    assert costs["ratio"] == pytest.approx(10.0)
    assert costs["success_delta"] == pytest.approx(-0.25)
    missing = client.get("/api/v1/costs/comparison", params={"policy_run": "nope"}).json()
    assert missing["policy"] is None and missing["ratio"] is None


def test_dashboard_is_served_after_the_api(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<div id=root></div>", encoding="utf-8")
    (dist / "assets").mkdir()
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(main, "WEB_DIST", dist)
    client = TestClient(main.create_app(settings))
    assert "root" in client.get("/").text
    assert client.get("/api/v1/health").json()["runs"] == 0
    # Client-side routes get index.html on a refresh; files and unknown API paths do not.
    assert "root" in client.get("/runs/some-run").text
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/favicon.svg").text == "<svg/>"
    assert client.get("/api/v1/nope").status_code == 404
    assert "root" in client.get("/../pyproject.toml").text
