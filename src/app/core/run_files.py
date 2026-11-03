"""Read and write a run folder: run.json, curve.jsonl, hacking.jsonl and eval.json.

The same files come from the toy runs here and from the GPU runs; `arl import` loads them.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from app.schemas.run import CurvePoint, EvalSummary, HackingExample, RunSummary

RUN_FILE = "run.json"
CURVE_FILE = "curve.jsonl"
HACKING_FILE = "hacking.jsonl"
EVAL_FILE = "eval.json"


@dataclass(frozen=True)
class RunFiles:
    summary: RunSummary
    curve: list[CurvePoint]
    hacking: list[HackingExample]
    eval: EvalSummary | None


def _jsonl(rows: Iterable[BaseModel]) -> str:
    return "".join(row.model_dump_json() + "\n" for row in rows)


def write_run(
    folder: Path,
    summary: RunSummary,
    curve: Iterable[CurvePoint] = (),
    hacking: Iterable[HackingExample] = (),
    eval_summary: EvalSummary | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RUN_FILE).write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    (folder / CURVE_FILE).write_text(_jsonl(curve), encoding="utf-8")
    (folder / HACKING_FILE).write_text(_jsonl(hacking), encoding="utf-8")
    if eval_summary is not None:
        (folder / EVAL_FILE).write_text(eval_summary.model_dump_json(indent=2), encoding="utf-8")
    else:
        (folder / EVAL_FILE).unlink(missing_ok=True)
    return folder


def _read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def read_run(folder: Path) -> RunFiles:
    """Load and validate a run folder. Raises FileNotFoundError without run.json."""
    summary = RunSummary.model_validate_json((folder / RUN_FILE).read_text(encoding="utf-8"))
    eval_path = folder / EVAL_FILE
    return RunFiles(
        summary=summary,
        curve=_read_jsonl(folder / CURVE_FILE, CurvePoint),
        hacking=_read_jsonl(folder / HACKING_FILE, HackingExample),
        eval=EvalSummary.model_validate_json(eval_path.read_text(encoding="utf-8"))
        if eval_path.exists()
        else None,
    )
