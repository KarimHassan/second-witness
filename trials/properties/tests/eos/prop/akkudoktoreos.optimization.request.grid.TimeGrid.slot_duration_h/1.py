import numpy as np
import pendulum
import pytest

from akkudoktoreos.optimization.request.grid import TimeGrid


def make_grid(interval_seconds, **overrides):
    origin = pendulum.datetime(2025, 6, 10, 0, 0, 0, tz="UTC")
    start = pendulum.datetime(2025, 6, 10, 10, 0, 0, tz="UTC")
    slots_per_hour = 3600 // interval_seconds
    values = {
        "interval_seconds": interval_seconds,
        "start": start,
        "observation": start,
        "origin": origin,
        "first": 10 * slots_per_hour,  # 10 h after origin
        "control_slots": 24 * slots_per_hour,
        "requested_tail_slots": 12 * slots_per_hour,
        "prediction_hours": 48,
        "configured_tail_slots": 12 * slots_per_hour,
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
    assert make_grid(interval_seconds).slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_is_finite_float(interval_seconds):
    result = make_grid(interval_seconds).slot_duration_h
    assert isinstance(result, float)
    assert np.isfinite(result)


@pytest.mark.parametrize(
    "interval_seconds, slots, expected_hours",
    [
        (900, 4, 1.0),  # 4 * 900 s / 3600 = 1.0 h
        (900, 96, 24.0),  # 96 * 900 s / 3600 = 24.0 h
        (3600, 24, 24.0),  # 24 * 3600 s / 3600 = 24.0 h
    ],
)
def test_slot_duration_h_sums_to_elapsed_hours(interval_seconds, slots, expected_hours):
    total = slots * make_grid(interval_seconds).slot_duration_h
    assert total == pytest.approx(expected_hours)


@pytest.mark.parametrize("interval_seconds", [900, 3600])
def test_slot_duration_h_is_reciprocal_of_slots_per_hour(interval_seconds):
    grid = make_grid(interval_seconds)
    # 900 s: 4 * 0.25 = 1; 3600 s: 1 * 1.0 = 1
    assert grid.slot_duration_h * grid.slots_per_hour == pytest.approx(1.0)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25
        (3600, 1.0),  # 3600 / 3600 = 1.0
    ],
)
def test_slot_duration_h_ignores_observation_within_slot(interval_seconds, expected_hours):
    # A run part way through slot 0 does not shorten the slot duration itself.
    observation = pendulum.datetime(2025, 6, 10, 10, 5, 0, tz="UTC")
    grid = make_grid(interval_seconds, observation=observation)
    assert grid.slot_duration_h == pytest.approx(expected_hours)


@pytest.mark.parametrize(
    "interval_seconds, expected_hours",
    [
        (900, 0.25),  # 900 / 3600 = 0.25
        (3600, 1.0),  # 3600 / 3600 = 1.0
    ],
)
def test_slot_duration_h_independent_of_horizon_lengths(interval_seconds, expected_hours):
    grid = make_grid(
        interval_seconds,
        control_slots=7,
        requested_tail_slots=3,
        configured_tail_slots=5,
        prediction_hours=72,
    )
    assert grid.slot_duration_h == pytest.approx(expected_hours)
