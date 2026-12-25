# ASSUMPTION, NOT TAKEN FROM THE DOCUMENTATION: the structure of PlanningProblem was
# not supplied, and neither it nor the implementation was inspected. These tests use
# a stand-in that assumes:
#   problem.batteries, problem.vehicles : sequences of storages
#   storage.initial_soc_wh              : state of charge at slot 0 [Wh]
# These tests have not been run. A failure reporting a stand-in mismatch says nothing
# about whether the function is correct. In that case, replace _problem() with a real
# PlanningProblem. A pass covers only behaviour with this stand-in, not integration
# with the real class.

from types import SimpleNamespace

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.simulate import initial_state


def _problem(batteries_wh, vehicles_wh):
    return SimpleNamespace(
        batteries=[SimpleNamespace(initial_soc_wh=v) for v in batteries_wh],
        vehicles=[SimpleNamespace(initial_soc_wh=v) for v in vehicles_wh],
    )


def _state(batteries_wh, vehicles_wh):
    try:
        return initial_state(_problem(batteries_wh, vehicles_wh))
    except AttributeError as error:
        pytest.fail(f"Stand-in mismatch, correctness NOT assessed: {error}")


def test_returns_numpy_array_with_one_entry_per_storage():
    result = _state([1000.0, 2000.0], [3000.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)  # 2 batteries + 1 vehicle = 3


def test_batteries_come_before_vehicles():
    result = _state([5000.0], [20000.0])
    # battery 5000 Wh, then vehicle 20000 Wh
    np.testing.assert_allclose(result, [5000.0, 20000.0])


def test_order_within_each_group_is_preserved():
    result = _state([7000.0, 1500.0], [40000.0, 12000.0])
    # batteries [7000, 1500], then vehicles [40000, 12000]; deliberately unsorted
    np.testing.assert_allclose(result, [7000.0, 1500.0, 40000.0, 12000.0])


def test_fractional_watt_hours_are_not_truncated():
    result = _state([1234.5], [6789.25])
    # values are already in Wh, so no conversion: 1234.5 and 6789.25
    np.testing.assert_allclose(result, [1234.5, 6789.25])


def test_batteries_only():
    result = _state([2500.0, 3500.0], [])
    np.testing.assert_allclose(result, [2500.0, 3500.0])  # no vehicle entries


def test_vehicles_only():
    result = _state([], [18000.0])
    np.testing.assert_allclose(result, [18000.0])  # no battery entries


# NOT SETTLED: the documentation given does not describe how PlanningProblem holds storages or their initial charge, so which fields and units should supply the slot 0 value in Wh?
