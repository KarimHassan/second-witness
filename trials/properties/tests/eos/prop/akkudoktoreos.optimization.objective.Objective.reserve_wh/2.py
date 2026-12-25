# NOT RUNNABLE AS DELIVERED: these tests are no evidence yet that reserve_wh is correct.
# The outline does not say how to build a PlanningProblem, and I could not inspect the package.
# Rather than invent that API, I left it to be filled in at _build_case().
# Until then, every test is reported as SKIPPED.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def _build_case(kind):
    """Return (problem, number_of_slots, number_of_batteries, index_with_reserve).

    Fill in with a real PlanningProblem for each kind:
      "none":  at least one battery, and no battery has a reserve (index_with_reserve = None)
      "one":   exactly one battery, with a reserve that applies in at least one slot
      "mixed": two batteries, only the one at index_with_reserve has a reserve
    """
    pytest.skip(f"PlanningProblem construction for case {kind!r} has not been filled in")


def _reserve(objective, battery):
    result = objective.reserve_wh(battery)
    assert isinstance(result, np.ndarray)
    return result


def test_empty_when_no_battery_has_a_reserve():
    problem, _, n_batteries, _ = _build_case("none")
    objective = Objective(problem)
    for battery in range(n_batteries):
        # documented: empty if no battery has a reserve, so size = 0
        assert _reserve(objective, battery).size == 0


def test_one_value_per_slot_start_and_one_after_the_last_slot():
    problem, n_slots, _, battery = _build_case("one")
    result = _reserve(Objective(problem), battery)
    # n_slots slot starts + 1 value after the last slot = n_slots + 1
    assert result.shape == (n_slots + 1,)


def test_reserve_is_finite_and_not_negative():
    problem, _, _, battery = _build_case("one")
    result = _reserve(Objective(problem), battery)
    # an amount of energy held back cannot be below 0 Wh; 0 means none applies
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)


def test_applicable_reserve_is_not_all_zero():
    problem, _, _, battery = _build_case("one")
    # the case has a reserve applying in at least one slot, so some value is > 0 Wh
    assert np.any(_reserve(Objective(problem), battery) > 0.0)


def test_battery_without_reserve_is_zero_when_another_has_one():
    problem, n_slots, n_batteries, with_reserve = _build_case("mixed")
    objective = Objective(problem)
    for battery in range(n_batteries):
        if battery == with_reserve:
            continue
        # not empty, because one battery has a reserve: n_slots + 1 values, each 0 Wh
        np.testing.assert_array_equal(_reserve(objective, battery), np.zeros(n_slots + 1))


@pytest.mark.parametrize("kind, expected", [("none", False), ("one", True), ("mixed", True)])
def test_has_reserve_agrees_with_the_case(kind, expected):
    problem = _build_case(kind)[0]
    # has_reserve: whether any battery of the problem has a reserve
    assert bool(Objective(problem).has_reserve) is expected


def test_repeated_calls_give_the_same_reserve():
    problem, _, _, battery = _build_case("one")
    objective = Objective(problem)
    first = _reserve(objective, battery).copy()
    # the objective is prepared once, so asking again must not change the answer
    np.testing.assert_array_equal(_reserve(objective, battery), first)


# NOT SETTLED: the Wh reference of the reserve is not stated; is it stored (DC) or deliverable (AC) energy, and is it counted from empty or from the minimum state of charge?
