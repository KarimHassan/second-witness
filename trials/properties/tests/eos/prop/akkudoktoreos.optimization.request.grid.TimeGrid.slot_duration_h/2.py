import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(interval_seconds, **overrides):
    """Build a consistent grid for a run exactly on a slot boundary at 10:00 UTC."""
    slots_per_hour = 3600 // interval_seconds
    start = pendulum.datetime(2025, 6, 15, 10, 0, 0, tz="UTC")
    values = {
        "interval_seconds": interval_seconds,
        "start": start,
        "observation": start,
        "origin": pendulum.datetime(2025, 6, 15, 0, 0, 0, tz="UTC"),
        "first": 10 * slots_per_hour,  # 10 h after the start of the local day
        "control_slots": 24 * slots_per_hour,  # 24 h control horizon
        "requested_tail_slots": 12 * slots_per_hour,  # 12 h tail
        "prediction_hours": 48,
        "configured_tail_slots": 12 * slots_per_hour,  # 12 h tail
    }
    values.update(overrides)
    return TimeGrid(**values)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 s / 3600 s/h = 0.25 h
        (3600, 1.0),  # 3600 s / 3600 s/h = 1.0 h
    ],
)
def test_slot_duration_h_converts_seconds_to_hours(interval_seconds, expected_hours):
    grid = make_grid(interval_seconds)

    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_is_finite_and_positive(interval_seconds):
    duration = make_grid(interval_seconds).slot_duration_h

    assert np.isfinite(duration)
    assert duration > 0  # a slot has a positive length


@pytest.mark.parametrize(
    "interval_seconds, slots_in_one_day",
    [
        (900, 96),  # 24 h * 4 slots/h = 96
        (3600, 24),  # 24 h * 1 slot/h = 24
    ],
)
def test_slot_duration_h_over_one_day_of_slots_gives_24_hours(interval_seconds, slots_in_one_day):
    grid = make_grid(interval_seconds)

    assert slots_in_one_day * grid.slot_duration_h == pytest.approx(24.0)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_does_not_depend_on_position_or_horizon(interval_seconds):
    grid = make_grid(
        interval_seconds,
        start=pendulum.datetime(2025, 1, 3, 17, 0, 0, tz="UTC"),
        observation=pendulum.datetime(2025, 1, 3, 17, 5, 0, tz="UTC"),  # within slot 0
        origin=pendulum.datetime(2025, 1, 3, 0, 0, 0, tz="UTC"),
        first=17 * (3600 // interval_seconds),  # 17 h after the start of the day
        control_slots=7,
        requested_tail_slots=3,
        prediction_hours=72,
        configured_tail_slots=5,
    )

    # interval_seconds / 3600 s/h, whatever the other fields are
    assert grid.slot_duration_h == pytest.approx(interval_seconds / 3600)
