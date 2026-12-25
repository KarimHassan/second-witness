# ASSUMPTION, NOT FROM THE DOCUMENTATION: the structure of PlanningProblem was not provided.
# These tests use a stand-in object with `.batteries` and `.vehicles` sequences, whose items
# carry `.initial_soc_wh`. Check these names against the real class before relying on any result.
# An AttributeError means the stand-in is wrong and says nothing about the function.
# Even if all tests pass, they do not show that the function works with a real PlanningProblem.
from types import SimpleNamespace

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.simulate import initial_state


def make_problem(battery_wh, vehicle_wh):
    return SimpleNamespace(
        batteries=[SimpleNamespace(initial_soc_wh=v) for v in battery_wh],
        vehicles=[SimpleNamespace(initial_soc_wh=v) for v in vehicle_wh],
    )


def test_returns_numpy_array_with_one_entry_per_storage():
    result = initial_state(make_problem([1000.0, 2000.0], [3000.0]))
    assert isinstance(result, np.ndarray)
    # 2 batteries + 1 vehicle = 3 entries
    assert result.shape == (3,)


def test_batteries_come_before_vehicles():
    # The vehicle value is smaller, so sorting by value would give the wrong order
    result = initial_state(make_problem([8000.0], [1500.0]))
    # [battery 8000 Wh, vehicle 1500 Wh]
    np.testing.assert_allclose(result, [8000.0, 1500.0])


def test_order_within_each_group_is_kept():
    result = initial_state(make_problem([5000.0, 1200.0], [30000.0, 7000.0]))
    # batteries (5000, 1200), then vehicles (30000, 7000)
    np.testing.assert_allclose(result, [5000.0, 1200.0, 30000.0, 7000.0])


def test_only_batteries():
    result = initial_state(make_problem([2500.0, 3500.0], []))
    # 2 batteries + 0 vehicles = [2500, 3500]
    np.testing.assert_allclose(result, [2500.0, 3500.0])


def test_only_vehicles():
    result = initial_state(make_problem([], [20000.0]))
    # 0 batteries + 1 vehicle = [20000]
    np.testing.assert_allclose(result, [20000.0])


def test_fractional_watt_hours_are_not_truncated():
    result = initial_state(make_problem([1234.5], [6789.25]))
    # values are already in Wh: [1234.5, 6789.25]
    assert result == pytest.approx([1234.5, 6789.25])


# NOT SETTLED: the documentation does not say which PlanningProblem fields hold each storage's slot-0 charge or in what unit; are they stored directly in Wh, or derived from a percentage and a capacity?
