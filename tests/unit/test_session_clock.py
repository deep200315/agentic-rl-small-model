"""The session clock checkpoints on time and stops before the session limit (fake clock)."""

from app.config import Settings
from app.core.train.session import MARGIN_S, SessionClock


class FakeClock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def clock_with(hours: float = 10.5) -> tuple[SessionClock, FakeClock]:
    fake = FakeClock()
    clock = SessionClock(
        started_at=fake.now, stop_after_s=hours * 3600, checkpoint_every_s=1800, clock=fake
    )
    return clock, fake


def test_checkpoint_is_due_every_30_minutes_after_the_last_save() -> None:
    clock, fake = clock_with()
    fake.now += 1799
    assert not clock.checkpoint_due()
    fake.now += 1
    assert clock.checkpoint_due()
    clock.mark_saved()
    assert not clock.checkpoint_due()


def test_stops_when_one_more_step_would_cut_into_the_margin() -> None:
    clock, fake = clock_with(hours=1.0)
    clock.record_step(600)  # 10-minute steps: needs 15 min plus the margin
    fake.now += 3600 - (1.5 * 600 + MARGIN_S) - 1
    assert not clock.should_stop()
    fake.now += 2
    assert clock.should_stop()


def test_the_step_estimate_follows_slow_recent_steps() -> None:
    clock, _ = clock_with()
    assert clock.next_step_estimate_s() == 0.0
    for seconds in (100, 100, 400):
        clock.record_step(seconds)
    assert clock.next_step_estimate_s() == 400  # the last step, longer than the mean


def test_a_session_started_earlier_has_less_time_left() -> None:
    fake = FakeClock()
    settings = Settings(session_started_at=fake.now - 10 * 3600, session_stop_hours=10.5)
    clock = SessionClock.from_settings(settings, clock=fake)
    assert clock.remaining_s() == 1800
    assert not clock.should_stop()  # 30 min left, no step measured yet: more than the margin
    clock.record_step(900)
    assert clock.should_stop()  # a 15-minute step (x1.5) plus the margin does not fit
