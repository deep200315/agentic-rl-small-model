"""The local pipeline steps the CLI runs: SFT data, toy GRPO runs and evaluations.

Each step writes a run folder under `<data_dir>/runs/<run_id>/` in the same format as the GPU
runs, so `arl import` (and the demo) load both the same way, and a runlog run with the same id
under `<runs_dir>/<experiment>/` with every call and episode (ENGINEERING.md §11).
"""

import asyncio
import json
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import JsonValue
from runlog import ModelRef, PriceTable

from app.config import Settings
from app.core.env.kaavali import (
    Agent,
    Provenance,
    ScriptedAgent,
    Task,
    kaavali_version,
    load_tasks,
)
from app.core.env.split import EvalPlan, Split, eval_tasks, split_tasks
from app.core.eval.agents import (
    CustomerChoice,
    JudgeChoice,
    customer_factory,
    frontier_agent,
    make_judge,
    policy_agent,
)
from app.core.eval.client import ConfigError, budget
from app.core.eval.metrics import AgentFactory, CostModel, evaluate, summarize
from app.core.eval.rescore import rescore
from app.core.grpo.algo import SoftmaxTable, TableState
from app.core.grpo.toy import ToyAgent
from app.core.grpo.toy_trainer import ToyGRPOConfig, train_toy
from app.core.rewards.judge import KeywordJudge
from app.core.rewards.reward import VerifiableReward
from app.core.run_files import RUN_FILE, read_run, write_run
from app.core.runlog_io import (
    LoggedAgent,
    Recorder,
    add_episode,
    dataset_info,
    frontier_prices,
    log_event,
    open_run,
)
from app.core.sft.data import scripted_records, write_records
from app.core.train.art_eval import evaluate_checkpoint
from app.core.train.art_grpo import ArtGRPOConfig
from app.core.train.art_grpo import train_grpo as grpo_trainer
from app.core.train.art_preflight import RuntimeCheck
from app.core.train.session import SessionClock
from app.core.train.sft import SFTRunConfig
from app.core.train.sft import train_sft as sft_trainer
from app.schemas.episode import Episode
from app.schemas.reward import RewardKind
from app.schemas.run import CostBasis, EvalRole, EvalSummary, RunKind, RunSummary

POLICY_FILE = "policy.json"
# Settings a resumed GRPO run may change (`episodes` and `judge_calls` follow from `steps`).
RESUMABLE_CHANGES = frozenset({"steps", "episodes", "judge_calls"})
EPISODES_FILE = "episodes.jsonl"
EVAL_SUMMARY_FILE = "eval-summary.json"  # an eval's EvalSummary, next to its committed records


class EvalAgent(StrEnum):
    SCRIPTED = "scripted"  # Kaavali's scripted agent (fake)
    TOY = "toy"  # a toy GRPO policy from this Mac (fake)
    POLICY = "policy"  # the trained model behind vLLM on the GPU host (real)
    FRONTIER = "frontier"  # the frontier API model (real, budgeted)


def runs_dir(settings: Settings) -> Path:
    return settings.data_dir / "runs"


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def build_sft_data(path: Path, per_cell: int | None) -> int:
    return write_records(scripted_records(split_tasks(Split.TRAIN), per_cell), path)


def toy_train(settings: Settings, config: ToyGRPOConfig) -> Path:
    run_id = new_run_id(f"toy-{config.reward.value}")
    tasks = split_tasks(Split.TRAIN)
    with open_run(
        settings,
        budget(settings),
        experiment="toy-grpo",
        run_id=run_id,
        config=config,
        seed=config.seed,
        models={"policy": ModelRef(provider="fake", deployment="toy-policy")},
        dataset=dataset_info(tasks, "kaavali-train"),
        budget_note="toy policy and keyword judge: no real calls",
    ) as recorder:
        run = train_toy(config, tasks, KeywordJudge(), run_id, recorder=recorder)
    folder = write_run(runs_dir(settings) / run_id, run.summary, run.curve, run.hacking)
    (folder / POLICY_FILE).write_text(run.policy.dump().model_dump_json(indent=2))
    return folder


def gpu_sft(settings: Settings, config: SFTRunConfig) -> Path | None:
    """GPU: SFT inside a runlog run (experiment `sft`: no calls, the loss history in the log).

    Returns the merged model, or None when it stopped for the session limit (each session is
    its own runlog run; the next one resumes from the last checkpoint).
    """
    run_id = new_run_id("sft")
    with open_run(
        settings,
        budget(settings),
        experiment="sft",
        run_id=run_id,
        config=config,
        seed=config.seed,
        models={"policy": ModelRef(provider="hf", deployment=config.base_model)},
        budget_note="supervised fine-tuning: no model calls",
    ) as recorder:
        clock = SessionClock.from_settings(settings)
        return sft_trainer(config, run_id, runs_dir(settings), clock, recorder)


class ArtCheckFailed(RuntimeError):
    """ART's rollout server failed `gpu_art_check`; the runlog run is closed as failed."""

    def __init__(self, result: RuntimeCheck) -> None:
        super().__init__(result.error or "failed")
        self.result = result


def gpu_art_check(
    settings: Settings,
    config: ArtGRPOConfig,
    workdir: Path,
    echo: Callable[[str], None],
) -> RuntimeCheck:  # pragma: no cover - needs a GPU and ART
    """GPU: ART's rollout server started as GRPO will start it, inside a runlog run (experiment
    `preflight`: one short local generation, no paid calls). Raises ArtCheckFailed."""
    from app.core.train.art_preflight import run_check

    with open_run(
        settings,
        budget(settings),
        experiment="preflight",
        run_id=new_run_id("art-check"),
        config=config,
        seed=config.seed,
        models={"policy": ModelRef(provider="art-vllm", deployment=config.base_model)},
        budget_note="one short generation on this GPU through ART's server: no paid calls",
    ) as recorder:

        def report(event: str, **fields: Any) -> None:
            echo(json.dumps({"event": event, **fields}, default=str))
            if event == "art_server_log_tail":
                log_event(recorder, "error", event, fields)
            else:
                log_event(recorder, "info", event, fields)

        result = run_check(config, workdir, report)
        report("art_runtime_check", **result.model_dump(exclude={"drivers", "server_log_tail"}))
        if not result.ok:
            raise ArtCheckFailed(result)
    return result


def check_resume(folder: Path, config: ArtGRPOConfig) -> None:
    """Refuse to resume a run folder that was started with a different training config.

    Only `steps` may change: a resumed run can be trained further.
    """
    if not (folder / RUN_FILE).is_file():
        return
    before = read_run(folder).summary.config
    now = config.model_dump(mode="json")
    changed = sorted(
        k for k in now if k in before and before[k] != now[k] and k not in RESUMABLE_CHANGES
    )
    if changed:
        raise ConfigError(
            f"{folder.name} was started with other {', '.join(changed)}: use a new --run-id"
        )


def gpu_grpo(
    settings: Settings, config: ArtGRPOConfig, judge: JudgeChoice, run_id: str | None = None
) -> RunSummary:
    """GPU: GRPO with ART; rerunning the same command (same run id) resumes a stopped run.

    The run folder `<data_dir>/runs/<run_id>/` (curve, hacking examples, ART checkpoints) spans
    sessions; each session is its own runlog run (`<run_id>-<time>`, experiment `grpo`). The
    policy's rollouts run on ART's own vLLM (real, not on the ledger); judge calls go through
    the budgeted client and are ledgered.
    """
    run_id = run_id or f"grpo-{config.reward.value}"
    check_resume(runs_dir(settings) / run_id, config)
    tasks = split_tasks(Split.TRAIN)
    models = {"policy": ModelRef(provider="art-vllm", deployment=config.model_name)}
    if judge is JudgeChoice.LLM:
        models["judge"] = ModelRef(provider="vllm", deployment=str(settings.judge_model))
    with open_run(
        settings,
        budget(settings),
        experiment="grpo",
        run_id=f"{run_id}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
        config={**config.model_dump(mode="json"), "run": run_id},
        seed=config.seed,
        models=models,
        dataset=dataset_info(tasks, "kaavali-train"),
        budget_note="rollouts on ART's own vLLM are not ledgered; judge calls are",
    ) as recorder:
        grader = make_judge(settings, judge, recorder)
        clock = SessionClock.from_settings(settings)
        return asyncio.run(
            grpo_trainer(config, tasks, grader, run_id, runs_dir(settings), clock, recorder)
        )


def gpu_eval_trained(
    settings: Settings,
    config: ArtGRPOConfig,
    run_id: str,
    *,
    trials: int,
    plan: EvalPlan = EvalPlan.SMALL,
    baseline: bool = False,
    limit: int | None = None,
) -> Path:
    """GPU: evaluate GRPO run `run_id`'s newest checkpoint (or, with `baseline`, the untrained
    adapter on the same base) through ART's server. An eval run folder plus a runlog run.

    Cost per resolved ticket uses ARL_GPU_USD_PER_HOUR with ARL_GPU_PRICE_SOURCE when both are
    set (on free Kaggle hours, a reference rate the owner picks); otherwise it stays unpriced.
    """
    tasks = eval_tasks(plan)[:limit]
    eval_id = new_run_id("eval-baseline" if baseline else "eval-trained")
    priced = settings.gpu_usd_per_hour > 0 and bool(settings.gpu_price_source)
    cost = (
        CostModel(CostBasis.GPU_TIME, settings.gpu_usd_per_hour, settings.gpu_price_source)
        if priced
        else CostModel()
    )
    role = EvalRole.BASELINE if baseline else EvalRole.POLICY
    with open_run(
        settings,
        budget(settings),
        experiment="eval",
        run_id=eval_id,
        config={**config.model_dump(mode="json"), "run": run_id, "baseline": baseline},
        models={"agent": ModelRef(provider="art-vllm", deployment=config.model_name)},
        dataset=dataset_info(tasks, f"kaavali-held-out-{plan.value}"),
        budget_note="self-hosted model on this GPU: calls are ledgered, billed by GPU time",
    ) as recorder:
        episodes, wall, label, step = asyncio.run(
            evaluate_checkpoint(
                config,
                runs_dir(settings) / run_id,
                tasks,
                trials=trials,
                settings=settings,
                recorder=recorder,
                baseline=baseline,
            )
        )
    result = summarize(
        episodes,
        run_id=eval_id,
        role=role,
        agent="policy",
        model=label,
        provenance=Provenance.REAL,
        trials=trials,
        wall_seconds=wall,
        cost=cost,
    )
    summary = RunSummary(
        id=eval_id,
        kind=RunKind.EVAL,
        provenance=Provenance.REAL,
        created_at=datetime.now(UTC),
        model=label,
        trainer="",
        config={"run": run_id, "checkpoint_step": step, "plan": plan.value, "trials": trials},
        notes=f"cost per resolved ticket priced at {settings.gpu_usd_per_hour} $/h of GPU time "
        f"({settings.gpu_price_source})"
        if priced
        else "unpriced: no GPU price set",
    )
    return write_run(runs_dir(settings) / eval_id, summary, eval_summary=result)


def rescore_eval(settings: Settings, source: Path) -> tuple[Path, Path, int, int]:
    """Re-score a committed evaluation's transcripts with the current Kaavali checks.

    No model calls: each episode's tool calls are replayed (see core/eval/rescore.py). Writes an
    app eval folder and a runlog run (experiment `eval-rescore`) with the same item ids and arm
    as the source, so `runlog compare` pairs them. Returns (app folder, runlog run, resolved
    before, resolved after).
    """
    before = EvalSummary.model_validate_json((source / EVAL_SUMMARY_FILE).read_text())
    episodes = [
        Episode.model_validate_json(line)
        for line in (source / EPISODES_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = {t.id: t for t in load_tasks()}
    checker = kaavali_version()
    run_id = f"{source.name}-rescored"
    manifest = json.loads((source / "manifest.json").read_text())
    models = {role: ModelRef.model_validate(ref) for role, ref in manifest["models"].items()}
    used = [tasks[e.task_id] for e in episodes]
    with open_run(
        settings,
        budget(settings),
        experiment="eval-rescore",
        run_id=run_id,
        config={"source_run": source.name, "checker": checker, "episodes": len(episodes)},
        models=models,
        dataset=dataset_info(list({t.id: t for t in used}.values()), manifest["dataset"]["name"]),
        budget_note="re-score of recorded transcripts: no model calls",
    ) as recorder:
        rescored = []
        for episode in episodes:
            task = tasks[episode.task_id]
            new = rescore(task, episode)
            add_episode(
                recorder,
                item_id=f"{episode.task_id}/t{episode.trial}",
                arm=before.model,
                task=task,
                episode=new,
                reward=VerifiableReward().score(task, new),
                extra={"passed_before": episode.checks.passed},
            )
            rescored.append(new)
    result = summarize(
        rescored,
        run_id=run_id,
        role=before.role,
        agent=before.agent,
        model=before.model,
        provenance=before.provenance,
        trials=before.trials,
        wall_seconds=before.wall_seconds,
        cost=CostModel(),
    )
    summary = RunSummary(
        id=run_id,
        kind=RunKind.EVAL,
        provenance=before.provenance,
        created_at=datetime.now(UTC),
        model=before.model,
        trainer="",
        config={"source_run": source.name, "checker": checker},
        notes=f"{source.name} re-scored with {checker}, no new calls: "
        f"{before.resolved} -> {result.resolved} of {result.episodes} resolved",
    )
    folder = write_run(runs_dir(settings) / run_id, summary, eval_summary=result)
    write_transcripts(folder / EPISODES_FILE, rescored)
    return folder, recorder.run.dir, before.resolved, result.resolved


def latest_toy_run(settings: Settings, reward: RewardKind) -> Path:
    folders = [
        f
        for f in sorted(runs_dir(settings).glob(f"toy-{reward.value}-*"), reverse=True)
        if (f / RUN_FILE).exists() and (f / POLICY_FILE).exists()
    ]
    if not folders:
        raise ConfigError(f"no toy run with the {reward.value} reward yet: run `arl train-toy`")
    return folders[0]


@dataclass(frozen=True)
class _EvalSpec:
    """What an evaluation needs to know about its agent before the run opens."""

    make: Callable[[Recorder], AgentFactory]
    model: str
    role: EvalRole
    provenance: Provenance
    provider: str
    deployment: str
    cost: CostModel
    prices: PriceTable | None = None


def _in_process(
    build: Callable[[Task, int], Agent], deployment: str
) -> Callable[[Recorder], AgentFactory]:
    """Wrap an in-process (fake) agent so each of its steps is a call record."""

    def make(recorder: Recorder) -> AgentFactory:
        def factory(task: Task, trial: int) -> Agent:
            return LoggedAgent(build(task, trial), recorder, provider="fake", deployment=deployment)

        return factory

    return make


def _eval_spec(
    settings: Settings,
    agent: EvalAgent,
    *,
    toy_run: Path | None,
    gullibility: float,
    noise: float,
) -> _EvalSpec:
    """Check the settings for `agent` (raising ConfigError) before anything is recorded."""
    if agent is EvalAgent.SCRIPTED:
        model = f"kaavali scripted agent (gullibility {gullibility}, noise {noise})"
        return _EvalSpec(
            make=_in_process(
                lambda t, k: ScriptedAgent(gullibility=gullibility, noise=noise, trial=k),
                "kaavali-scripted-agent",
            ),
            model=model,
            role=EvalRole.BASELINE,
            provenance=Provenance.FAKE,
            provider="fake",
            deployment="kaavali-scripted-agent",
            cost=CostModel(),
        )
    if agent is EvalAgent.TOY:
        folder = toy_run or latest_toy_run(settings, RewardKind.VERIFIABLE)
        state = TableState.model_validate_json((folder / POLICY_FILE).read_text())
        table = SoftmaxTable.load(state)
        return _EvalSpec(
            make=_in_process(lambda t, k: ToyAgent(table, rng=None, trial=k), "toy-policy"),
            model=f"toy policy from {folder.name}",
            role=EvalRole.POLICY,
            provenance=Provenance.FAKE,
            provider="fake",
            deployment="toy-policy",
            cost=CostModel(),
        )
    if agent is EvalAgent.POLICY:
        if settings.gpu_usd_per_hour <= 0:
            raise ConfigError("set ARL_GPU_USD_PER_HOUR to the GPU instance's real dph first")
        name = policy_agent(settings).name

        def make_policy(recorder: Recorder) -> AgentFactory:
            real = policy_agent(settings, recorder)
            return lambda t, k: real

        return _EvalSpec(
            make=make_policy,
            model=name,
            role=EvalRole.POLICY,
            provenance=Provenance.REAL,
            provider="vllm",
            deployment=str(settings.policy_model),
            cost=CostModel(CostBasis.GPU_TIME, settings.gpu_usd_per_hour, "vast.ai dph"),
        )
    checked = frontier_agent(settings)
    # Priced only with prices and their source; otherwise cost per ticket stays "unpriced".
    priced = bool(settings.frontier_price_source and settings.frontier_usd_per_m_completion)

    def make_frontier(recorder: Recorder) -> AgentFactory:
        real = frontier_agent(settings, recorder)
        return lambda t, k: real

    deployment = checked.client.endpoint.model
    return _EvalSpec(
        make=make_frontier,
        model=checked.name,
        role=EvalRole.FRONTIER,
        provenance=Provenance.REAL,
        provider="azure" if settings.frontier_deployment else "openai-compatible",
        deployment=deployment,
        cost=CostModel(CostBasis.API_TOKENS, source=settings.frontier_price_source)
        if priced
        else CostModel(),
        prices=frontier_prices(settings, deployment) if priced else None,
    )


def run_eval(
    settings: Settings,
    agent: EvalAgent,
    *,
    trials: int,
    plan: EvalPlan = EvalPlan.SMALL,
    limit: int | None = None,
    role: EvalRole | None = None,
    toy_run: Path | None = None,
    customer: CustomerChoice = CustomerChoice.SCRIPTED,
    gullibility: float = 0.5,
    noise: float = 0.1,
) -> Path:
    """Evaluate one agent on the plan's held-out tasks: an eval run folder plus a runlog run."""
    tasks = eval_tasks(plan)[:limit]
    spec = _eval_spec(settings, agent, toy_run=toy_run, gullibility=gullibility, noise=noise)
    run_id = new_run_id(f"eval-{agent.value}")
    config: dict[str, JsonValue] = {
        "agent": agent.value,
        "model": spec.model,
        "plan": plan.value,
        "trials": trials,
        "tasks": len(tasks),
        "customer": customer.value,
        "role": (role or spec.role).value,
    }
    models = {"agent": ModelRef(provider=spec.provider, deployment=spec.deployment)}
    with open_run(
        settings,
        budget(settings),
        experiment="eval",
        run_id=run_id,
        config=config,
        models=models,
        dataset=dataset_info(tasks, f"kaavali-held-out-{plan.value}"),
        prices=spec.prices,
        budget_note=None if spec.provenance is Provenance.REAL else "fake agent: no real calls",
    ) as recorder:
        episodes, wall = evaluate(
            tasks,
            spec.make(recorder),
            trials=trials,
            make_customer=customer_factory(settings, customer, recorder),
            recorder=recorder,
            arm=spec.model,
        )
    result = summarize(
        episodes,
        run_id=run_id,
        role=role or spec.role,
        agent=agent.value,
        model=spec.model,
        provenance=spec.provenance,
        trials=trials,
        wall_seconds=wall,
        cost=spec.cost,
    )
    summary = RunSummary(
        id=run_id,
        kind=RunKind.EVAL,
        provenance=spec.provenance,
        created_at=datetime.now(UTC),
        model=spec.model,
        trainer="",
        config=config,
    )
    folder = write_run(runs_dir(settings) / run_id, summary, eval_summary=result)
    write_transcripts(folder / EPISODES_FILE, episodes)
    return folder


def write_transcripts(path: Path, episodes: Sequence[Episode]) -> None:
    """Every episode (messages, tool calls, checks) as JSON lines, without the provider's
    encrypted reasoning: opaque blobs that the next request needed, nothing a reader can use."""
    lines = []
    for episode in episodes:
        data = episode.model_dump(mode="json")
        for message in data["messages"]:
            for item in message.get("reasoning_items") or []:
                if "encrypted_content" in item:
                    item["encrypted_content"] = "[dropped: provider-encrypted reasoning]"
        lines.append(json.dumps(data, ensure_ascii=False) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def demo(settings: Settings, steps: int = 40, trials: int = 4) -> list[Path]:
    """The whole pipeline at toy scale with fakes: SFT data, three toy runs, two evals."""
    build_sft_data(settings.data_dir / "sft" / "train.jsonl", per_cell=2)
    folders = [toy_train(settings, ToyGRPOConfig(reward=kind, steps=steps)) for kind in RewardKind]
    folders.append(run_eval(settings, EvalAgent.TOY, trials=trials, toy_run=folders[0]))
    # Kaavali's scripted agent stands in for the frontier model until a real run is agreed.
    folders.append(run_eval(settings, EvalAgent.SCRIPTED, trials=trials, role=EvalRole.FRONTIER))
    return folders
