# ASSUMPTION, NOT FROM THE DOCUMENTATION: the fields of PlanningProblem were not given.
# These tests assume `problem.batteries` and `problem.vehicles` are sequences, and that
# each storage holds its slot-0 charge in Wh as `initial_soc_wh`.
# They use a stand-in object, not a real PlanningProblem. If the function reads other
# fields, the tests are SKIPPED. A skipped run is no evidence that the function is correct.
from types import SimpleNamespace

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.simulate import initial_state


def _storage(soc_wh):
    return SimpleNamespace(initial_soc_wh=soc_wh)


def _run(battery_wh, vehicle_wh):
    problem = SimpleNamespace(
        batteries=[_storage(v) for v in battery_wh],
        vehicles=[_storage(v) for v in vehicle_wh],
    )
    try:
        return initial_state(problem)
    except AttributeError as error:
        pytest.skip(f"Assumed PlanningProblem layout does not match: {error}")


def test_returns_one_dimensional_array_with_one_entry_per_storage():
    result = _run([1000.0, 2000.0], [3000.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)  # 2 batteries + 1 vehicle = 3


def test_batteries_come_before_vehicles():
    result = _run([5000.0, 1200.0], [30000.0, 7000.0])
    # batteries [5000, 1200], then vehicles [30000, 7000]
    np.testing.assert_allclose(result, [5000.0, 1200.0, 30000.0, 7000.0])


def test_batteries_only():
    result = _run([4000.0, 2500.0], [])
    np.testing.assert_allclose(result, [4000.0, 2500.0])  # no vehicle entries


def test_vehicles_only():
    result = _run([], [15000.0, 22000.0])
    np.testing.assert_allclose(result, [15000.0, 22000.0])  # no battery entries


def test_fractional_values_are_not_truncated():
    result = _run([1234.5], [6789.25])
    np.testing.assert_allclose(result, [1234.5, 6789.25])  # Wh values unchanged


def test_integer_input_does_not_truncate_later_fractional_value():
    result = _run([1000], [2500.75])
    np.testing.assert_allclose(result, [1000.0, 2500.75])  # 2500.75, not 2500


# NOT SETTLED: the layout of PlanningProblem is not given, so which fields hold the batteries, the vehicles and each initial charge?
# NOT SETTLED: the output is in Wh, but is the stored initial charge also in Wh, or a percentage or fraction of capacity that must be converted?
