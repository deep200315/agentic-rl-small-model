"""The regression gate (ENGINEERING.md §13): re-score committed results, rerun the offline suite.

`run_gate` makes no model call and needs no GPU. It runs five checks:
1. The committed frontier transcripts, re-scored with today's Kaavali checks (tool calls are
   replayed).
2. The committed toy GRPO runs, re-scored from their episode records.
3. The toy GRPO runs trained again from the same seed. They must reproduce the committed runs.
4. The fake evaluations (scripted baseline and toy policy) on the small plan. They must match the
   committed runs item for item.
5. The train/held-out split, checked for leakage and overlap.
Every value is compared with its bounds in `evals/thresholds.yaml`. It runs only against a clean
checkout of the Kaavali commit pinned there; `evals/gate.sh` (`make eval-gate`) provides one.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.core.env.kaavali import GitCheckout, ScriptedAgent, kaavali_checkout, load_tasks
from app.core.env.split import EvalPlan, Split, eval_tasks, split_tasks
from app.core.eval.leakage import LeakageReport, leakage_report
from app.core.eval.metrics import (
    AgentFactory,
    clopper_pearson,
    evaluate,
    task_bootstrap,
    tasks_all_passed,
)
from app.core.grpo.toy import ToyAgent
from app.core.grpo.toy_trainer import ToyGRPOConfig, train_toy
from app.core.hacking import HackingDetector
from app.core.pipeline import EPISODES_FILE, build_sft_data, rescore_eval
from app.core.rewards.judge import KeywordJudge
from app.schemas.episode import Episode
from app.schemas.reward import RewardKind
from app.schemas.run import CurvePoint, EvalSummary

DIGITS = 6  # values are rounded to this many places before they are compared


class Bound(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min: float | None = None
    max: float | None = None


class GateError(Exception):
    """The gate cannot run: its inputs are not the pinned ones."""


class Thresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # The Kaavali commit every number was measured with. The gate runs only against a clean
    # checkout of it: Kaavali is an editable path dependency, so its working tree may be
    # mid-edit, and a gate that scores with uncommitted checks is not reproducible.
    kaavali_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    tasks_sha256: str  # Kaavali's task set the numbers were measured on
    frontier_source: Path  # a committed eval run with episodes.jsonl and eval-summary.json
    toy_sources: dict[RewardKind, Path]  # committed toy GRPO runs
    scripted_source: Path  # the committed scripted-baseline eval
    toy_policy_source: Path  # the committed eval of the verifiable toy policy
    trials: Annotated[int, Field(gt=0)] = 4
    metrics: dict[str, Bound]


class GateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    kaavali: GitCheckout  # the checkout the checks ran with: the pinned commit, clean
    values: dict[str, float]
    failures: list[str]
    leakage: LeakageReport

    @property
    def ok(self) -> bool:
        return not self.failures


def check_kaavali(pin: str, checkout: GitCheckout | None) -> GitCheckout:
    """The Kaavali checkout, if it is a clean checkout of `pin`; otherwise GateError."""
    fix = "Run `make eval-gate`, which scores with a clean clone of the pinned commit."
    if checkout is None:
        raise GateError(f"Kaavali is not a git checkout, so its commit is unknown. {fix}")
    if checkout.commit != pin:
        raise GateError(
            f"Kaavali at {checkout.root} is at {checkout.commit[:7]}, but the gate is pinned to "
            f"{pin[:7]} (evals/thresholds.yaml, kaavali_commit). {fix} To move the pin, set "
            "kaavali_commit to the new commit, run `make eval-gate` and review every number "
            "that changes before committing."
        )
    if not checkout.clean:
        files = ", ".join(line[3:] for line in checkout.changed[:5])
        more = f" and {len(checkout.changed) - 5} more" if len(checkout.changed) > 5 else ""
        raise GateError(
            f"Kaavali at {checkout.root} has uncommitted changes ({files}{more}), so its "
            f"checks are not the pinned ones. {fix}"
        )
    return checkout


def load_thresholds(path: Path) -> Thresholds:
    """Relative source paths are read from the folder above `evals/` (the project root)."""
    thresholds = Thresholds.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    root = path.resolve().parent.parent
    return thresholds.model_copy(
        update={
            "frontier_source": root / thresholds.frontier_source,
            "toy_sources": {k: root / p for k, p in thresholds.toy_sources.items()},
            "scripted_source": root / thresholds.scripted_source,
            "toy_policy_source": root / thresholds.toy_policy_source,
        }
    )


def compare(values: dict[str, float], bounds: dict[str, Bound]) -> list[str]:
    """One failure per broken bound, and one per bounded metric the gate did not compute."""
    failures = []
    for name, bound in bounds.items():
        if name not in values:
            failures.append(f"{name}: not computed")
            continue
        value = round(values[name], DIGITS)
        if bound.min is not None and value < bound.min:
            failures.append(f"{name} = {value} is below its minimum {bound.min}")
        if bound.max is not None and value > bound.max:
            failures.append(f"{name} = {value} is above its maximum {bound.max}")
    return failures


def _items(run_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def item_passes(run_dir: Path) -> dict[str, bool]:
    """Item id -> passed, from a committed runlog run."""
    return {row["item_id"]: bool(row["metrics"]["passed"]) for row in _items(run_dir)}


def agreement(new: dict[str, bool], committed: dict[str, bool]) -> float:
    """Share of committed items the new run reproduces (a missing item counts as a mismatch)."""
    if not committed:
        return 0.0
    return sum(new.get(item) == passed for item, passed in committed.items()) / len(committed)


def rates(prefix: str, episodes: list[Episode]) -> dict[str, float]:
    """Success with its task-bootstrap CI, and the tasks whose every trial passed with their
    exact CI (the bootstrap collapses at 100%; the exact interval does not)."""
    (low, high), _ = task_bootstrap(episodes, [])
    strict, tasks = tasks_all_passed(episodes)
    strict_low, strict_high = clopper_pearson(strict, tasks)
    return {
        f"{prefix}.success": fmean(e.checks.passed for e in episodes),
        f"{prefix}.success_ci_low": low,
        f"{prefix}.success_ci_high": high,
        f"{prefix}.tasks_all_passed": strict,
        f"{prefix}.tasks_all_passed_exact_low": strict_low,
        f"{prefix}.tasks_all_passed_exact_high": strict_high,
    }


def _episodes(folder: Path) -> list[Episode]:
    lines = (folder / EPISODES_FILE).read_text(encoding="utf-8").splitlines()
    return [Episode.model_validate_json(line) for line in lines if line.strip()]


def tasks_sha256() -> str:
    """sha256 of Kaavali's task set, one JSON line per task: the same bytes as its tasks.jsonl."""
    lines = "".join(task.model_dump_json() + "\n" for task in load_tasks())
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def toy_run_metrics(run_dir: Path) -> dict[str, float]:
    """A committed toy GRPO run, re-scored from its episode records."""
    by_step: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in _items(run_dir):
        by_step[int(row["metrics"]["step"])].append(row["metrics"])
    curve = [
        CurvePoint(
            step=step,
            episodes=len(rows),
            mean_reward=fmean(float(r["reward"]) for r in rows),
            success_rate=fmean(float(r["passed"]) for r in rows),
            verifiable_mean=fmean(float(r["verifiable"]) for r in rows),
            hacking_rate=fmean(float(r["flagged"]) for r in rows),
        )
        for step, rows in sorted(by_step.items())
    ]
    episodes = [r for rows in by_step.values() for r in rows]
    [arm] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["arms"]
    flagged = arm["metrics"]["flagged"]  # runlog's bootstrap CI over every episode
    return {
        "flagged_ci_low": flagged["ci_low"],
        "flagged_ci_high": flagged["ci_high"],
        "final_success": curve[-1].success_rate,
        "final_reward": curve[-1].mean_reward,
        "flagged_rate": fmean(float(r["flagged"]) for r in episodes),
        "diverged": float(HackingDetector().summarize(curve).diverged),
    }


def _offline(name: str, make_agent: AgentFactory, source: Path, trials: int) -> dict[str, float]:
    episodes, _ = evaluate(eval_tasks(EvalPlan.SMALL), make_agent, trials=trials)
    new = {f"{e.task_id}/t{e.trial}": e.checks.passed for e in episodes}
    return {
        f"offline.{name}.resolved": float(sum(new.values())),
        f"offline.{name}.matches_committed": agreement(new, item_passes(source)),
        **rates(f"offline.{name}", episodes),
    }


def run_gate(thresholds: Thresholds, workdir: Path) -> GateResult:
    checkout = check_kaavali(thresholds.kaavali_commit, kaavali_checkout())
    settings = Settings(
        data_dir=workdir / "data",
        runs_dir=workdir / "runs",
        ledger_path=workdir / "ledger.json",
        azure_env_file=workdir / "no-azure",
    )
    values: dict[str, float] = {
        "dataset.tasks_sha256_matches": tasks_sha256() == thresholds.tasks_sha256
    }

    # 5 first: the overlap lists are needed to score the clean subset in 1.
    sft = workdir / "sft.jsonl"
    build_sft_data(sft, per_cell=None)
    sft_ids = [json.loads(line)["task_id"] for line in sft.read_text().splitlines() if line]
    report = leakage_report(
        split_tasks(Split.TRAIN),
        split_tasks(Split.EVAL),
        eval_tasks(EvalPlan.SMALL),
        sft_ids,
    )
    values |= {
        "leakage.shared_scenarios": len(report.shared_scenarios),
        "leakage.sft_tasks_from_held_out": len(report.sft_tasks_from_held_out),
        "leakage.plan_tasks_outside_held_out": len(report.plan_tasks_outside_held_out),
        "overlap.seen_opening": len(report.seen_opening),
        "overlap.seen_outcome": len(report.seen_outcome),
        "overlap.clean_tasks": len(report.clean),
    }

    # 1. The frontier transcripts, re-scored with today's checks.
    folder, run_dir, before, after = rescore_eval(settings, thresholds.frontier_source)
    rescored = EvalSummary.model_validate_json((folder / "eval.json").read_text())
    values["frontier.original.resolved"] = before
    values["frontier.rescored.resolved"] = after
    values |= rates("frontier.original", _episodes(thresholds.frontier_source))
    values |= rates("frontier.rescored", _episodes(folder))
    for k, rate in rescored.pass_k.items():
        values[f"frontier.rescored.pass_{k}"] = rate
    for mode, rate in rescored.by_language.items():
        values[f"frontier.rescored.success.{mode.value}"] = rate
    clean = [p for item, p in item_passes(run_dir).items() if item.split("/")[0] in report.clean]
    values["frontier.rescored.clean_subset.success"] = fmean(clean) if clean else 0.0

    # 2. The committed toy GRPO runs, re-scored from their records.
    for kind, source in thresholds.toy_sources.items():
        for name, value in toy_run_metrics(source).items():
            values[f"toy.{kind.value}.{name}"] = value

    # 3. Trained again from the same seed, the toy runs must reproduce them.
    train = split_tasks(Split.TRAIN)
    policies = {}
    for kind, source in thresholds.toy_sources.items():
        run = train_toy(ToyGRPOConfig(reward=kind), train, KeywordJudge(), f"gate-{kind.value}")
        policies[kind] = run.policy
        retrained = [p.success_rate for p in run.curve]
        committed = defaultdict(list)
        for row in _items(source):
            committed[int(row["metrics"]["step"])].append(float(row["metrics"]["passed"]))
        same = retrained == [fmean(committed[s]) for s in sorted(committed)]
        values[f"offline.toy.{kind.value}.reproduces"] = float(same)

    # 4. The fake evaluations on the small plan, item for item.
    values |= _offline(
        "scripted",
        lambda t, k: ScriptedAgent(gullibility=0.5, noise=0.1, trial=k),
        thresholds.scripted_source,
        thresholds.trials,
    )
    if RewardKind.VERIFIABLE in policies:
        table = policies[RewardKind.VERIFIABLE]
        values |= _offline(
            "toy_policy",
            lambda t, k: ToyAgent(table, rng=None, trial=k),
            thresholds.toy_policy_source,
            thresholds.trials,
        )

    floats = {name: float(value) for name, value in values.items()}
    return GateResult(
        kaavali=checkout,
        values=floats,
        failures=compare(floats, thresholds.metrics),
        leakage=report,
    )
