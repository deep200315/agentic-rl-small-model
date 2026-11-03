"""Train / held-out split of Kaavali's 400 tasks, by base scenario, and the evaluation plans.

All four language versions of a scenario land on the same side, so the held-out set never
contains a translation of a training task. Within each intent, every third scenario (by id) is
held out: 30 of 100 scenarios, 120 of 400 tasks.

The small evaluation plan (the default) plays every held-out scenario once, in one language,
rotating through the four: 30 tasks, so 30 x 4 trials is about 500 agent calls. The full plan
is all 120 held-out tasks.
"""

from collections import defaultdict
from enum import StrEnum

from app.core.env.kaavali import LanguageMode, Task, load_tasks


class Split(StrEnum):
    TRAIN = "train"
    EVAL = "eval"


def held_out_bases(tasks: list[Task]) -> frozenset[str]:
    by_intent: dict[str, set[str]] = defaultdict(set)
    for task in tasks:
        by_intent[task.intent].add(task.base_id)
    return frozenset(
        base for bases in by_intent.values() for i, base in enumerate(sorted(bases)) if i % 3 == 2
    )


def split_tasks(split: Split, tasks: list[Task] | None = None) -> list[Task]:
    tasks = load_tasks() if tasks is None else tasks
    held_out = held_out_bases(tasks)
    return [t for t in tasks if (t.base_id in held_out) == (split is Split.EVAL)]


class EvalPlan(StrEnum):
    SMALL = "small"
    FULL = "full"


def eval_tasks(plan: EvalPlan, tasks: list[Task] | None = None) -> list[Task]:
    held_out = split_tasks(Split.EVAL, tasks)
    if plan is EvalPlan.FULL:
        return held_out
    languages = list(LanguageMode)
    bases = sorted({t.base_id for t in held_out})
    pick = {base: languages[i % len(languages)] for i, base in enumerate(bases)}
    return [t for t in held_out if t.language == pick[t.base_id]]
