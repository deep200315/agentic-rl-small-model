"""The local pipeline steps the CLI runs: SFT data, toy GRPO runs and evaluations.

Each step writes a run folder under `<data_dir>/runs/<run_id>/` in the same format as the GPU
runs, so `arl import` (and the demo) load both the same way.
"""

import secrets
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from app.config import Settings
from app.core.env.kaavali import Agent, Provenance, ScriptedAgent, Task
from app.core.env.split import EvalPlan, Split, eval_tasks, split_tasks
from app.core.eval.agents import CustomerChoice, customer_factory, frontier_agent, policy_agent
from app.core.eval.client import ConfigError
from app.core.eval.metrics import AgentFactory, CostModel, evaluate, summarize
from app.core.grpo.algo import SoftmaxTable, TableState
from app.core.grpo.toy import ToyAgent
from app.core.grpo.toy_trainer import ToyGRPOConfig, train_toy
from app.core.rewards.judge import KeywordJudge
from app.core.run_files import RUN_FILE, write_run
from app.core.sft.data import scripted_records, write_records
from app.schemas.reward import RewardKind
from app.schemas.run import CostBasis, EvalRole, RunKind, RunSummary

POLICY_FILE = "policy.json"
EPISODES_FILE = "episodes.jsonl"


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
    run = train_toy(config, split_tasks(Split.TRAIN), KeywordJudge(), run_id)
    folder = write_run(runs_dir(settings) / run_id, run.summary, run.curve, run.hacking)
    (folder / POLICY_FILE).write_text(run.policy.dump().model_dump_json(indent=2))
    return folder


def latest_toy_run(settings: Settings, reward: RewardKind) -> Path:
    folders = [
        f
        for f in sorted(runs_dir(settings).glob(f"toy-{reward.value}-*"), reverse=True)
        if (f / RUN_FILE).exists() and (f / POLICY_FILE).exists()
    ]
    if not folders:
        raise ConfigError(f"no toy run with the {reward.value} reward yet: run `arl train-toy`")
    return folders[0]


def _scripted(gullibility: float, noise: float) -> AgentFactory:
    def make(task: Task, trial: int) -> Agent:
        return ScriptedAgent(gullibility=gullibility, noise=noise, trial=trial)

    return make


def _toy(folder: Path) -> AgentFactory:
    table = SoftmaxTable.load(TableState.model_validate_json((folder / POLICY_FILE).read_text()))

    def make(task: Task, trial: int) -> Agent:
        return ToyAgent(table, rng=None, trial=trial)

    return make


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
    """Evaluate one agent on the plan's held-out tasks and write an eval run folder."""
    tasks = eval_tasks(plan)[:limit]
    cost = CostModel()
    provenance = Provenance.FAKE
    if agent is EvalAgent.SCRIPTED:
        make = _scripted(gullibility, noise)
        model = f"kaavali scripted agent (gullibility {gullibility}, noise {noise})"
        default_role = EvalRole.BASELINE
    elif agent is EvalAgent.TOY:
        folder = toy_run or latest_toy_run(settings, RewardKind.VERIFIABLE)
        make = _toy(folder)
        model = f"toy policy from {folder.name}"
        default_role = EvalRole.POLICY
    elif agent is EvalAgent.POLICY:
        if settings.gpu_usd_per_hour <= 0:
            raise ConfigError("set ARL_GPU_USD_PER_HOUR to the GPU instance's real dph first")
        real = policy_agent(settings)
        make, model, default_role = (lambda t, k: real), real.name, EvalRole.POLICY
        cost = CostModel(CostBasis.GPU_TIME, settings.gpu_usd_per_hour, "vast.ai dph")
        provenance = Provenance.REAL
    else:
        real = frontier_agent(settings)
        if not settings.frontier_price_source or not settings.frontier_usd_per_m_completion:
            raise ConfigError(
                "set ARL_FRONTIER_USD_PER_M_PROMPT / _COMPLETION and ARL_FRONTIER_PRICE_SOURCE "
                "from the provider's price page first"
            )
        make, model, default_role = (lambda t, k: real), real.name, EvalRole.FRONTIER
        cost = CostModel(CostBasis.API_TOKENS, source=settings.frontier_price_source)
        provenance = Provenance.REAL
    episodes, wall = evaluate(
        tasks, make, trials=trials, make_customer=customer_factory(settings, customer)
    )
    run_id = new_run_id(f"eval-{agent.value}")
    result = summarize(
        episodes,
        run_id=run_id,
        role=role or default_role,
        agent=agent.value,
        model=model,
        provenance=provenance,
        trials=trials,
        wall_seconds=wall,
        cost=cost,
    )
    summary = RunSummary(
        id=run_id,
        kind=RunKind.EVAL,
        provenance=provenance,
        created_at=datetime.now(UTC),
        model=model,
        trainer="",
        config={
            "agent": agent.value,
            "plan": plan.value,
            "trials": trials,
            "tasks": len(tasks),
            "customer": customer.value,
        },
    )
    folder = write_run(runs_dir(settings) / run_id, summary, eval_summary=result)
    lines = "".join(e.model_dump_json() + "\n" for e in episodes)
    (folder / EPISODES_FILE).write_text(lines, encoding="utf-8")
    return folder


def demo(settings: Settings, steps: int = 40, trials: int = 4) -> list[Path]:
    """The whole pipeline at toy scale with fakes: SFT data, three toy runs, two evals."""
    build_sft_data(settings.data_dir / "sft" / "train.jsonl", per_cell=2)
    folders = [toy_train(settings, ToyGRPOConfig(reward=kind, steps=steps)) for kind in RewardKind]
    folders.append(run_eval(settings, EvalAgent.TOY, trials=trials, toy_run=folders[0]))
    # Kaavali's scripted agent stands in for the frontier model until a real run is agreed.
    folders.append(run_eval(settings, EvalAgent.SCRIPTED, trials=trials, role=EvalRole.FRONTIER))
    return folders
