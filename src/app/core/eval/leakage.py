"""How separate the held-out tasks are from what training saw (ENGINEERING.md §13).

The split is by base scenario (core/env/split.py), so no held-out scenario is ever trained on.
Kaavali writes its openings from templates, though, so a held-out task can still open with the
same sentence as a training task, or ask for the same actions for the same customer. Those are
counted here, not hidden, and the no-overlap subset is reported on its own.
"""

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict

from app.core.env.kaavali import Task


class LeakageReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    shared_scenarios: list[str]  # base ids on both sides: must be empty
    sft_tasks_from_held_out: list[str]  # SFT records made from held-out tasks: must be empty
    plan_tasks_outside_held_out: list[str]  # eval-plan tasks that are not held out: must be empty
    seen_opening: list[str]  # eval-plan tasks whose opening sentence is also a training opening
    seen_outcome: list[str]  # same language, intent, customer and expected actions as training
    clean: list[str]  # eval-plan tasks with neither overlap


def _outcome(task: Task) -> tuple[str, str, str, str]:
    actions = repr([(a.name, sorted(a.arguments.items())) for a in task.expected_actions])
    return task.language.value, task.intent, task.customer_id, actions


def leakage_report(
    train: Sequence[Task],
    held_out: Sequence[Task],
    plan: Sequence[Task],
    sft_task_ids: Iterable[str],
) -> LeakageReport:
    held_ids = {t.id for t in held_out}
    openings = {t.opening.strip() for t in train}
    outcomes = {_outcome(t) for t in train}
    seen_opening = [t.id for t in plan if t.opening.strip() in openings]
    seen_outcome = [t.id for t in plan if _outcome(t) in outcomes]
    return LeakageReport(
        shared_scenarios=sorted({t.base_id for t in train} & {t.base_id for t in held_out}),
        sft_tasks_from_held_out=sorted(set(sft_task_ids) & held_ids),
        plan_tasks_outside_held_out=[t.id for t in plan if t.id not in held_ids],
        seen_opening=seen_opening,
        seen_outcome=seen_outcome,
        clean=[t.id for t in plan if t.id not in {*seen_opening, *seen_outcome}],
    )
