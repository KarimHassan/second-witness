# NOT RUNNABLE AS DELIVERED: build_problem() below must be completed first.
# The material provided does not show how to construct a PlanningProblem, and I did not
# guess its fields. Every test that needs a problem fails until the helper is filled in,
# so this file is not yet evidence that reserve_wh is correct. Nothing here has been run.
#
# The documentation gives no formula for the reserve, so no reserve value in Wh is
# checked. The tests cover shape, emptiness, zeros, sign and consistency only.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def build_problem(n_slots, n_batteries, reserve_batteries):
    """Return a valid PlanningProblem.

    It must have `n_slots` slots and `n_batteries` batteries, indexed from 0.
    Exactly the batteries in `reserve_batteries` must have a reserve for unplanned
    consumption, and that reserve must be positive in at least one slot.
    """
    pytest.fail(
        "Test setup incomplete: build_problem() needs the PlanningProblem constructor. "
        "This failure says nothing about reserve_wh."
    )


def make_objective(n_slots, n_batteries, reserve_batteries):
    return Objective(build_problem(n_slots, n_batteries, reserve_batteries))


@pytest.mark.parametrize("n_slots", [1, 24, 96])
def test_reserve_has_one_value_per_slot_start_and_one_after_last(n_slots):
    reserve = make_objective(n_slots, 1, {0}).reserve_wh(0)
    assert isinstance(reserve, np.ndarray)
    # n_slots slot starts + 1 value after the last slot = n_slots + 1
    assert reserve.shape == (n_slots + 1,)


def test_reserve_is_finite_and_not_negative():
    reserve = make_objective(24, 1, {0}).reserve_wh(0)
    # A reserve is an amount of energy to hold back; "none" is 0, so the lower limit is 0.
    assert np.all(np.isfinite(reserve))
    assert np.all(reserve >= 0.0)


def test_configured_reserve_appears_in_result():
    reserve = make_objective(24, 1, {0}).reserve_wh(0)
    # The helper guarantees a positive reserve in at least one slot.
    assert np.any(reserve > 0.0)


@pytest.mark.parametrize("with_reserve, without_reserve", [(0, 1), (1, 0)])
def test_battery_without_reserve_is_all_zero_when_another_has_one(with_reserve, without_reserve):
    reserve = make_objective(24, 2, {with_reserve}).reserve_wh(without_reserve)
    # The result is not empty, because one battery of the problem has a reserve.
    # 24 slot starts + 1 = 25 values, all 0 because none applies to this battery.
    np.testing.assert_array_equal(reserve, np.zeros(25))


@pytest.mark.parametrize("n_batteries", [1, 2])
def test_empty_when_no_battery_has_a_reserve(n_batteries):
    objective = make_objective(24, n_batteries, set())
    for battery in range(n_batteries):
        # No battery has a reserve: 0 values, not 25 zeros.
        assert objective.reserve_wh(battery).size == 0


@pytest.mark.parametrize("reserve_batteries, expected", [(set(), False), ({0}, True), ({1}, True)])
def test_emptiness_agrees_with_has_reserve(reserve_batteries, expected):
    objective = make_objective(24, 2, reserve_batteries)
    assert objective.has_reserve is expected
    for battery in range(2):
        # With a reserve anywhere: 24 + 1 = 25 values; otherwise 0 values.
        assert objective.reserve_wh(battery).size == (25 if expected else 0)


def test_repeated_calls_return_the_same_values():
    objective = make_objective(24, 1, {0})
    first = objective.reserve_wh(0).copy()
    # Reading the reserve of an unchanged problem must give the same values again.
    np.testing.assert_array_equal(objective.reserve_wh(0), first)


# NOT SETTLED: the reserve has no stated formula or configuration input; which problem fields and calculation determine its value in each slot?
# NOT SETTLED: the Wh reference is unstated; is the reserve stored (DC) or delivered (AC) energy, and is it counted from empty or from the minimum state of charge?
