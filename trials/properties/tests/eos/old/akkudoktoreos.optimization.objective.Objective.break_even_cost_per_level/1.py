# NOTE: These tests verify NOTHING until `_make_case` is filled in. All of them SKIP.
# The constructor of PlanningProblem was not provided, and inventing one would be a guess.
# A skipped run is not evidence that break_even_cost_per_level is correct.
# Even when filled in, they check only the documented shape and type of the result,
# not the break-even values, because no formula for them is documented.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def _make_case() -> tuple[Objective, int]:
    """Return an Objective and the index of one of its batteries.

    Build a PlanningProblem with at least one grid-chargeable battery here and
    return (Objective(problem), battery_index).
    """
    pytest.skip("PlanningProblem construction not provided; nothing was verified")


def test_break_even_cost_is_one_value_per_slot():
    objective, battery = _make_case()
    cost = objective.break_even_cost_per_level(battery)
    # reserve_wh has one value per slot start plus one after the last slot,
    # so the number of slots is len(reserve_wh) - 1.
    slots = len(objective.reserve_wh(battery)) - 1
    assert isinstance(cost, np.ndarray)
    assert cost.shape == (slots,)  # (slots + 1) - 1 = slots


def test_break_even_cost_is_finite_real_money():
    objective, battery = _make_case()
    cost = objective.break_even_cost_per_level(battery)
    # A penalty in EUR that is summed into a plan's penalty must be a real, finite number.
    assert np.isrealobj(cost)
    assert np.all(np.isfinite(cost))


# NOT SETTLED: "break-even penalty" has no formula (prices, efficiencies, losses, later value of the energy, slot length), so how is the EUR value of each slot calculated?
