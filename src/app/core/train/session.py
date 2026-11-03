"""One GPU session's wall-clock budget: when to checkpoint and when to stop.

Kaggle ends a session at 12 h. A long job checkpoints at least every `checkpoint_every_s`
and stops itself once the next step might not finish before `stop_after_s` (counted from the
session's start, which the stage script records), leaving `margin_s` to write and save results.
The next session runs the same command and resumes from the last checkpoint.
"""

import time
from collections.abc import Callable
from statistics import fmean

from app.config import Settings

MARGIN_S = 10 * 60.0  # time kept back to write run files and save the session's output


class SessionClock:
    def __init__(
        self,
        *,
        started_at: float,
        stop_after_s: float,
        checkpoint_every_s: float,
        clock: Callable[[], float] = time.time,
        margin_s: float = MARGIN_S,
    ) -> None:
        self.started_at = started_at
        self.stop_after_s = stop_after_s
        self.checkpoint_every_s = checkpoint_every_s
        self.clock = clock
        self.margin_s = margin_s
        self.last_save = clock()
        self.step_seconds: list[float] = []

    @classmethod
    def from_settings(
        cls, settings: Settings, clock: Callable[[], float] = time.time
    ) -> "SessionClock":
        return cls(
            started_at=settings.session_started_at or clock(),
            stop_after_s=settings.session_stop_hours * 3600,
            checkpoint_every_s=settings.checkpoint_minutes * 60,
            clock=clock,
        )

    def remaining_s(self) -> float:
        return self.started_at + self.stop_after_s - self.clock()

    def record_step(self, seconds: float) -> None:
        self.step_seconds.append(seconds)

    def next_step_estimate_s(self) -> float:
        """The longer of the last step and the mean of the last three (0 before any step)."""
        recent = self.step_seconds[-3:]
        return max(recent[-1], fmean(recent)) if recent else 0.0

    def should_stop(self) -> bool:
        """Stop now if one more step (with half again for safety) would cut into the margin."""
        return self.remaining_s() < 1.5 * self.next_step_estimate_s() + self.margin_s

    def checkpoint_due(self) -> bool:
        return self.clock() - self.last_save >= self.checkpoint_every_s

    def mark_saved(self) -> None:
        self.last_save = self.clock()
