"""`arl`: the command line. Thin: it parses options and calls core/ only."""

import json
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path
from typing import Annotated

import httpx
import typer
import uvicorn
from pydantic import ValidationError
from runlog.core.export import export_run
from runlog.core.validate import validate_run

from app.config import AzureDeployment, Settings, get_settings
from app.core import run_service
from app.core.backfill import check_ledger, write_backfill
from app.core.env.kaavali import BudgetExceededError, ProviderStoppedError
from app.core.env.split import EvalPlan
from app.core.eval.agents import CustomerChoice, JudgeChoice, make_judge
from app.core.eval.client import ConfigError, budget
from app.core.eval.frontier import call_plan, check_targets, recorded_smoke
from app.core.eval.gate import Bound, GateError, load_thresholds, run_gate
from app.core.eval.rescore import ReplayMismatch
from app.core.grpo.toy_trainer import ToyGRPOConfig
from app.core.pipeline import (
    EPISODES_FILE,
    EVAL_SUMMARY_FILE,
    ArtCheckFailed,
    EvalAgent,
    build_sft_data,
    demo,
    gpu_art_check,
    gpu_eval_trained,
    gpu_grpo,
    gpu_sft,
    rescore_eval,
    run_eval,
    toy_train,
)
from app.core.runlog_io import provider_error
from app.core.secret_scan import known_values, scan, tracked_files
from app.core.train.profiles import GPUProfile, grpo_config, sft_config
from app.core.train.session import SessionClock
from app.core.train.sft import SFTStopped, merge_adapter
from app.db.session import create_db_engine, init_db, session_factory
from app.schemas.reward import RewardKind
from app.schemas.run import EvalRole

app = typer.Typer(
    help="Small model vs frontier model: GRPO on a multi-turn support task.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
frontier = typer.Typer(
    help="The frontier model on the owner's Azure endpoints (.env.azure).", no_args_is_help=True
)
app.add_typer(frontier, name="frontier")


def _settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as exc:
        typer.echo(f"bad ARL_* setting: {exc.errors()[0]['loc']}: {exc.errors()[0]['msg']}")
        raise typer.Exit(2) from exc


def _import(settings: Settings, folders: list[Path]) -> None:
    engine = create_db_engine(settings)
    init_db(engine)
    with session_factory(engine)() as session:
        for folder in folders:
            summary = run_service.import_run(session, folder)
            typer.echo(f"imported {summary.id} ({summary.kind}, {summary.provenance})")


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def _budget_stop(settings: Settings, exc: BudgetExceededError | ProviderStoppedError) -> None:
    ledger = budget(settings).load()
    reason = "the call budget is used up" if isinstance(exc, BudgetExceededError) else exc
    _fail(
        f"stopped: {reason}\nreal calls used: {ledger.calls_used} of ARL_HARD_LIMIT="
        f"{settings.hard_limit}. Raise ARL_HARD_LIMIT only to a count the owner agreed."
    )


@app.command("sft-data")
def sft_data(
    out: Annotated[Path, typer.Option(help="JSONL file to write")] = Path(".arl/sft/train.jsonl"),
    per_cell: Annotated[
        int, typer.Option(help="Most records per (intent, language); 0 keeps every one")
    ] = 2,
) -> None:
    """Scripted successful conversations on the training tasks, as chat records for SFT."""
    count = build_sft_data(out, per_cell or None)
    typer.echo(f"wrote {count} records to {out}")


@app.command("train-toy")
def train_toy_cmd(
    reward: Annotated[RewardKind, typer.Option(help="Reward type")] = RewardKind.VERIFIABLE,
    steps: Annotated[int, typer.Option(min=1)] = 40,
    seed: int = 0,
    mix_weight: Annotated[float, typer.Option(min=0, max=1)] = 0.5,
) -> None:
    """GRPO on the toy policy in the real environment, with the fake judge (this Mac)."""
    settings = _settings()
    config = ToyGRPOConfig(reward=reward, steps=steps, seed=seed, mix_weight=mix_weight)
    folder = toy_train(settings, config)
    _import(settings, [folder])
    typer.echo(f"run folder: {folder}")


@app.command("eval")
def eval_cmd(
    agent: Annotated[EvalAgent, typer.Option(help="Agent to evaluate")] = EvalAgent.SCRIPTED,
    trials: Annotated[int, typer.Option(min=1, help="Trials per task (pass^k up to k)")] = 4,
    plan: Annotated[
        EvalPlan, typer.Option(help="small: 30 held-out tasks; full: all 120")
    ] = EvalPlan.SMALL,
    limit: Annotated[int | None, typer.Option(min=1, help="Only the plan's first N tasks")] = None,
    role: Annotated[EvalRole | None, typer.Option(help="Override the comparison role")] = None,
    toy_run: Annotated[Path | None, typer.Option(help="Toy run folder (agent=toy)")] = None,
    customer: CustomerChoice = CustomerChoice.SCRIPTED,
) -> None:
    """Task success, pass^k and cost per resolved ticket on held-out tasks."""
    settings = _settings()
    try:
        folder = run_eval(
            settings,
            agent,
            trials=trials,
            plan=plan,
            limit=limit,
            role=role,
            toy_run=toy_run,
            customer=customer,
        )
    except ConfigError as exc:
        _fail(str(exc))
    except (BudgetExceededError, ProviderStoppedError) as exc:
        _budget_stop(settings, exc)
    _import(settings, [folder])
    typer.echo(f"run folder: {folder}")


@app.command("demo")
def demo_cmd(steps: Annotated[int, typer.Option(min=1)] = 40) -> None:
    """The whole pipeline at toy scale with fakes: SFT data, 3 toy GRPO runs, 2 evals."""
    settings = _settings()
    folders = demo(settings, steps=steps)
    _import(settings, folders)


RewardOpt = Annotated[RewardKind, typer.Option(help="Reward type")]
BaseOpt = Annotated[str, typer.Option(help="Model to start from")]
StepsOpt = Annotated[int, typer.Option(min=1)]
ProfileOpt = Annotated[
    GPUProfile, typer.Option(help="a100: one 80 GB card (bf16); kaggle-t4: 2x T4 (fp16, 4-bit)")
]


@app.command("grpo-plan")
def grpo_plan(
    reward: RewardOpt = RewardKind.VERIFIABLE,
    profile: ProfileOpt = GPUProfile.A100,
    steps: StepsOpt = 40,
    tasks_per_step: StepsOpt = 8,
    group_size: Annotated[int, typer.Option(min=2)] = 6,
    step_seconds: Annotated[
        float | None, typer.Option(help="A measured step time (the smoke stage prints one)")
    ] = None,
) -> None:
    """What a GPU GRPO run will do: config, episodes, judge calls (and hours, given a step time)."""
    config = grpo_config(
        profile, reward, steps=steps, tasks_per_step=tasks_per_step, group_size=group_size
    )
    typer.echo(config.model_dump_json(indent=2))
    if step_seconds is not None:
        typer.echo(f"projected training time: {steps * step_seconds / 3600:.1f} h")


@app.command("train-sft")
def train_sft_cmd(
    profile: ProfileOpt = GPUProfile.A100,
    base_model: BaseOpt = "Qwen/Qwen3-4B-Instruct-2507",
    data: Path = Path("gpu/results/sft/train.jsonl"),
    out: Path = Path("gpu/results/sft"),
    max_steps: Annotated[int, typer.Option(help="> 0 caps the run (smoke test)")] = -1,
    merged_dir: Annotated[
        Path | None, typer.Option(help="Where the merged model goes (default OUT/merged)")
    ] = None,
) -> None:
    """GPU: SFT for format (LoRA), then the merged model; rerun the same command to resume."""
    settings = _settings()
    config = sft_config(
        profile,
        base_model=base_model,
        data=data,
        out=out,
        max_steps=max_steps,
        merged_dir=merged_dir,
    )
    try:
        merged = gpu_sft(settings, config)
    except SFTStopped as exc:
        _fail(f"SFT stopped: {exc}")
    if merged is None:
        typer.echo("stopped before the session limit; run the same command again to resume")
    else:
        typer.echo(f"merged model: {merged}")


@app.command("merge-sft")
def merge_sft_cmd(
    adapter: Annotated[Path, typer.Option(help="The SFT adapter (OUT/adapter)")],
    out: Annotated[Path, typer.Option(help="Where the merged 16-bit model goes")],
    profile: ProfileOpt = GPUProfile.A100,
    base_model: BaseOpt = "Qwen/Qwen3-4B-Instruct-2507",
) -> None:
    """GPU: rebuild the merged SFT model from its adapter (each Kaggle session does this)."""
    config = sft_config(profile, base_model=base_model)
    merged = merge_adapter(
        base_model,
        adapter,
        out,
        load_in_4bit=config.load_in_4bit,
        max_length=config.max_length,
    )
    typer.echo(f"merged model: {merged}")


@app.command("art-runtime-check")
def art_runtime_check_cmd(
    profile: ProfileOpt = GPUProfile.A100,
    reward: RewardOpt = RewardKind.VERIFIABLE,
    base_model: BaseOpt = "Qwen/Qwen3-4B-Instruct-2507",
    workdir: Annotated[
        Path | None,
        typer.Option(help="ART's working folder (default: next to --out, so the logs come back)"),
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Also write the result as JSON")] = None,
) -> None:
    """GPU: start ART's rollout server as GRPO will, get a few tokens, stop it. Run it first."""
    from app.core.train.art_preflight import check_workdir

    settings = _settings()
    config = grpo_config(profile, reward, base_model=base_model)
    folder = check_workdir(workdir, out)
    try:
        result = gpu_art_check(settings, config, folder, typer.echo)
        payload, message = result.model_dump_json(indent=2), None
    except ArtCheckFailed as exc:
        payload, message = exc.result.model_dump_json(indent=2), str(exc)
    except Exception as exc:  # the check itself broke: still leave a result behind
        typer.echo(traceback.format_exc(), err=True)
        message = f"{type(exc).__name__}: {exc}"
        payload = json.dumps({"ok": False, "error": message}, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")
    if message is not None:
        _fail(f"ART's rollout server failed its check: {message} (logs under {folder})")


@app.command("art-runtime-hook")
def art_runtime_hook_cmd(
    python: Annotated[Path, typer.Option(help="ART's vLLM runtime interpreter")],
) -> None:
    """GPU setup: make ART's runtime bind flashinfer to the real libcudart before tilelang's
    stub loads (src/app/core/train/art_runtime_hook.py)."""
    from app.core.train.art_runtime_hook import HOOK_MODULE, install_hook, site_packages_of

    site = site_packages_of(python)
    for path in install_hook(site):
        typer.echo(f"wrote {path}")
    check = subprocess.run(
        [str(python), "-c", f"import sys; print({HOOK_MODULE!r} in sys.modules)"],
        capture_output=True,
        text=True,
        env={"ARL_CUDART_FIRST": "0"},  # the hook module loads; torch is not imported
    )
    if check.stdout.strip() != "True":
        _fail(f"{python} did not load {HOOK_MODULE} at start: {check.stderr.strip()[-300:]}")
    typer.echo(f"{HOOK_MODULE} loads at the start of {python}")


@app.command("train-grpo")
def train_grpo_cmd(
    reward: RewardOpt = RewardKind.VERIFIABLE,
    profile: ProfileOpt = GPUProfile.A100,
    base_model: BaseOpt = "gpu/results/sft/merged",
    steps: StepsOpt = 40,
    tasks_per_step: StepsOpt = 8,
    group_size: Annotated[int, typer.Option(min=2)] = 6,
    judge: Annotated[JudgeChoice, typer.Option(help="fake = keyword judge")] = JudgeChoice.LLM,
    run_id: Annotated[
        str | None, typer.Option(help="Same id resumes a stopped run (default grpo-<reward>)")
    ] = None,
) -> None:
    """GPU: GRPO with ART on the training tasks; rerun the same command to resume."""
    settings = _settings()
    config = grpo_config(
        profile,
        reward,
        base_model=base_model,
        steps=steps,
        tasks_per_step=tasks_per_step,
        group_size=group_size,
    )
    if judge is JudgeChoice.LLM and config.judge_calls:
        left = settings.hard_limit - budget(settings).load().calls_used
        if left < config.judge_calls:
            _fail(
                f"this run makes {config.judge_calls} judge calls but only {left} are left "
                f"under ARL_HARD_LIMIT={settings.hard_limit}. Raise it only to an agreed count."
            )
    try:
        make_judge(settings, judge)  # settings are checked before a run opens
        summary = gpu_grpo(settings, config, judge, run_id)
    except ConfigError as exc:
        _fail(str(exc))
    typer.echo(f"run {summary.id}: {summary.notes}")


@app.command("eval-trained")
def eval_trained_cmd(
    reward: RewardOpt = RewardKind.VERIFIABLE,
    profile: ProfileOpt = GPUProfile.A100,
    base_model: BaseOpt = "gpu/results/sft/merged",
    run_id: Annotated[str | None, typer.Option(help="GRPO run (default grpo-<reward>)")] = None,
    baseline: Annotated[bool, typer.Option(help="The untrained adapter: SFT only")] = False,
    trials: Annotated[int, typer.Option(min=1)] = 4,
    plan: Annotated[EvalPlan, typer.Option(help="small: 30 tasks; full: 120")] = EvalPlan.SMALL,
    limit: Annotated[int | None, typer.Option(min=1, help="Only the plan's first N tasks")] = None,
) -> None:
    """GPU: evaluate a GRPO run's newest checkpoint through ART's own server."""
    settings = _settings()
    config = grpo_config(profile, reward, base_model=base_model)
    try:
        folder = gpu_eval_trained(
            settings,
            config,
            run_id or f"grpo-{reward.value}",
            trials=trials,
            plan=plan,
            baseline=baseline,
            limit=limit,
        )
    except (BudgetExceededError, ProviderStoppedError) as exc:
        _budget_stop(settings, exc)
    _import(settings, [folder])
    typer.echo(f"run folder: {folder}")


@app.command("session-left")
def session_left() -> None:
    """Seconds left in this GPU session before the self-stop (ARL_SESSION_STARTED_AT)."""
    typer.echo(f"{SessionClock.from_settings(_settings()).remaining_s():.0f}")


@frontier.command("check")
def frontier_check() -> None:
    """Which Azure deployments are configured. No network call; never shows a URL or a key."""
    settings = _settings()
    try:
        checks = check_targets(settings.azure_env_file)
    except ConfigError as exc:
        _fail(str(exc))
    for c in checks:
        v1 = "yes" if c.openai_v1_path else "NO"
        missing = ", ".join(c.missing) or "none"
        typer.echo(
            f"{c.deployment.value:9} model={c.model or '-'}  /openai/v1={v1}  missing={missing}"
        )


@frontier.command("plan")
def frontier_plan(
    plan: Annotated[EvalPlan, typer.Option(help="small: 30 tasks; full: 120")] = EvalPlan.SMALL,
    trials: Annotated[int, typer.Option(min=1)] = 4,
) -> None:
    """Agent calls one model's evaluation makes: hard cap, expected, rough tokens. No call."""
    typer.echo(call_plan(plan, trials).model_dump_json(indent=2))


@frontier.command("smoke")
def frontier_smoke(
    deployment: Annotated[AzureDeployment, typer.Argument(help="Azure deployment")],
) -> None:
    """Exactly ONE real call: auth, and whether the model calls verify_customer correctly."""
    settings = _settings()
    try:
        result, run_dir = recorded_smoke(settings, deployment)
    except ConfigError as exc:
        _fail(str(exc))
    except (BudgetExceededError, ProviderStoppedError) as exc:
        _budget_stop(settings, exc)
    except httpx.HTTPStatusError as exc:
        detail = provider_error(exc.response)
        out = settings.data_dir / "frontier" / f"smoke-{deployment.value}-error.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"HTTP {exc.response.status_code} {detail}\n", encoding="utf-8")
        _fail(f"the endpoint answered HTTP {exc.response.status_code} (call counted): {detail}")
    except httpx.HTTPError as exc:
        _fail(f"no answer from the endpoint: {type(exc).__name__} (call counted)")
    out = settings.data_dir / "frontier" / f"smoke-{deployment.value}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    (out.parent / f"smoke-{deployment.value}-error.txt").unlink(missing_ok=True)
    typer.echo(
        f"{deployment.value} ({result.model}): tool calls {result.tool_calls or 'none'}, "
        f"verify_customer correct: {result.verify_call_correct}, "
        f"tokens {result.prompt_tokens} in / {result.completion_tokens} out "
        f"(cached {result.cached_tokens}, reasoning {result.reasoning_tokens}), "
        f"{result.latency_ms:.0f} ms. Saved {out}; experiment log {run_dir}"
    )


@app.command("secret-scan")
def secret_scan_cmd(
    extra: Annotated[list[Path] | None, typer.Argument(help="More folders to scan")] = None,
) -> None:
    """Scan tracked files, local run outputs and given folders for secrets. Prints no secret."""
    settings = _settings()
    files = tracked_files(Path.cwd())
    for folder in [settings.data_dir, Path("runs"), *(extra or [])]:
        if folder.is_dir():
            files += [p for p in folder.rglob("*") if p.is_file()]
    findings = scan(files, known_values(settings.azure_env_file))
    for finding in findings:
        typer.echo(f"{finding.path}: {finding.kind}", err=True)
    if findings:
        raise typer.Exit(1)
    typer.echo(f"secret scan: {len(files)} files, nothing found")


@app.command("backfill-smoke")
def backfill_smoke_cmd(
    results: Annotated[Path, typer.Option(help="Where committed copies go")] = Path("results"),
) -> None:
    """Rebuild the five 2026-11-03 Azure smoke calls as runlog runs (no calls) and export them."""
    settings = _settings()
    try:
        check_ledger(settings.ledger_path)
    except ValueError as exc:
        _fail(str(exc))
    secrets = known_values(settings.azure_env_file)
    for folder in write_backfill(settings.runs_dir):
        report = validate_run(folder, secrets=secrets)
        if not report.ok:
            _fail(f"{folder}: " + "; ".join(report.errors))
        typer.echo(f"{export_run(folder, results, secrets=secrets)}")


@app.command("rescore")
def rescore_cmd(
    source: Annotated[Path, typer.Argument(help="A committed eval run, e.g. results/eval/<id>")],
    results: Annotated[Path, typer.Option(help="Where committed copies go")] = Path("results"),
) -> None:
    """Re-score an evaluation's recorded transcripts with today's Kaavali checks (no calls)."""
    settings = _settings()
    try:
        folder, run_dir, before, after = rescore_eval(settings, source)
    except ReplayMismatch as exc:
        _fail(f"the transcript does not replay: {exc}")
    secrets = known_values(settings.azure_env_file)
    report = validate_run(run_dir, secrets=secrets)
    if not report.ok:
        _fail(f"{run_dir}: " + "; ".join(report.errors))
    copy = export_run(run_dir, results, secrets=secrets)
    for name in (EPISODES_FILE, "eval.json"):
        target = EVAL_SUMMARY_FILE if name == "eval.json" else name
        shutil.copy2(folder / name, copy / target)
    _import(settings, [folder])
    typer.echo(f"resolved {before} -> {after}; experiment log {copy}")


def _bound_text(bound: Bound | None) -> str:
    if bound is None:
        return ""
    if bound.min is not None and bound.min == bound.max:
        return f"= {bound.min}"
    parts = [
        f">= {bound.min}" if bound.min is not None else "",
        f"<= {bound.max}" if bound.max is not None else "",
    ]
    return ", ".join(p for p in parts if p)


@app.command("eval-gate")
def eval_gate_cmd(
    thresholds: Annotated[Path, typer.Option(help="Bounds file")] = Path("evals/thresholds.yaml"),
    report: Annotated[Path | None, typer.Option(help="Also write the values as JSON")] = None,
) -> None:
    """Re-score the committed results and rerun the offline suite against the bounds (no calls)."""
    bounds = load_thresholds(thresholds)
    with tempfile.TemporaryDirectory(prefix="arl-gate-") as workdir:
        try:
            result = run_gate(bounds, Path(workdir))
        except GateError as exc:
            _fail(f"eval gate cannot run: {exc}")
        except ReplayMismatch as exc:
            _fail(f"the frontier transcript does not replay: {exc}")
    width = max(map(len, result.values))
    for name, value in result.values.items():
        typer.echo(
            f"{name:<{width}}  {round(value, 6):>10}  {_bound_text(bounds.metrics.get(name))}"
        )
    if report is not None:
        report.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    checker = f"Kaavali {result.kaavali.commit[:7]}, clean, at {result.kaavali.root}"
    if not result.ok:
        _fail(f"eval gate FAILED ({checker}):\n  " + "\n  ".join(result.failures))
    typer.echo(f"eval gate passed: {len(bounds.metrics)} bounds, checks from {checker}")


@app.command("import")
def import_cmd(folders: Annotated[list[Path], typer.Argument(help="Run folders")]) -> None:
    """Load run folders (for example from the GPU host) into the database."""
    _import(_settings(), folders)


@app.command("runs")
def runs_cmd() -> None:
    """Runs in the database, newest first."""
    settings = _settings()
    engine = create_db_engine(settings)
    init_db(engine)
    with session_factory(engine)() as session:
        for run in run_service.list_runs(session):
            final = run.final
            numbers = (
                f"reward {final.mean_reward:.2f} success {final.success_rate:.2f}" if final else ""
            )
            reward = run.reward_kind.value if run.reward_kind else "-"
            typer.echo(f"{run.id}  {run.kind.value:8} {reward:10} {run.provenance:4}  {numbers}")


@app.command("budget")
def budget_cmd() -> None:
    """Real model calls used against ARL_HARD_LIMIT."""
    settings = _settings()
    ledger = budget(settings).load()
    typer.echo(f"real calls used: {ledger.calls_used} / ARL_HARD_LIMIT={settings.hard_limit}")
    if ledger.stopped_reason:
        typer.echo(f"stopped: {ledger.stopped_reason}")


@app.command("serve")
def serve() -> None:
    """The API (and the built dashboard, if web/dist exists) on 127.0.0.1:8008."""
    settings = _settings()
    uvicorn.run("app.main:create_app", factory=True, host=settings.api_host, port=settings.api_port)
