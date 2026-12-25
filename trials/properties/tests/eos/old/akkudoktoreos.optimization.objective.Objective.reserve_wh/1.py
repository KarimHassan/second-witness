# IMPORTANT: these tests are NOT evidence yet. All of them are skipped until
# _build() is completed. A skipped test has not passed.
# The outline does not say how to construct a PlanningProblem or how to give a
# battery a reserve, and inventing those fields would be guesswork.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def _build(case: str) -> tuple[Objective, int]:
    """Return (objective, number_of_slots) for the requested case.

    Complete this with the real PlanningProblem constructor:
      "no_reserve":  two batteries (index 0 and 1), neither has a reserve.
      "one_reserve": two batteries, battery 0 has a reserve in at least one
                     slot, battery 1 has none.
    """
    pytest.skip(f"PlanningProblem construction for case '{case}' is not provided")


@pytest.mark.parametrize("battery", [0, 1])
def test_reserve_is_empty_if_no_battery_has_a_reserve(battery):
    objective, _ = _build("no_reserve")
    # "empty if no battery of the problem has a reserve": 0 elements
    assert objective.has_reserve is False
    assert np.asarray(objective.reserve_wh(battery)).size == 0


@pytest.mark.parametrize("battery", [0, 1])
def test_reserve_covers_every_slot_start_and_the_end(battery):
    objective, n_slots = _build("one_reserve")
    # n_slots slot starts + 1 value after the last slot = n_slots + 1
    assert objective.has_reserve is True
    assert np.asarray(objective.reserve_wh(battery)).shape == (n_slots + 1,)


def test_battery_without_reserve_is_zero_when_another_has_one():
    objective, n_slots = _build("one_reserve")
    # no reserve applies to battery 1: n_slots + 1 zeros, not an empty array
    np.testing.assert_array_equal(objective.reserve_wh(1), np.zeros(n_slots + 1))


def test_battery_with_reserve_has_finite_non_negative_energy():
    objective, _ = _build("one_reserve")
    reserve = np.asarray(objective.reserve_wh(0))
    # an amount of stored energy in Wh: finite and at least 0
    assert np.all(np.isfinite(reserve))
    assert np.all(reserve >= 0.0)
    # battery 0 has a reserve in at least one slot
    assert np.any(reserve > 0.0)


# NOT SETTLED: No formula or inputs are given for the reserve, so its values are untested. How is it calculated from the expected consumption, and in which slots does it apply?
# NOT SETTLED: "[Wh]" does not say which energy level is meant. Is it battery-side or AC energy, and is it measured from empty or from the minimum state of charge?
