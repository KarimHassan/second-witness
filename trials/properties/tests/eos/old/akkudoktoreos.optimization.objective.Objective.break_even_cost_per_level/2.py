"""Tests for Objective.break_even_cost_per_level.

WARNING: a passing or skipped run of this file is NOT evidence that the method is correct.
The numerical behaviour is untested for two reasons:
  * the outline does not show how to build a PlanningProblem, and
  * the documentation gives no formula for the break-even penalty.

To run the output checks, implement make_problem() with a real PlanningProblem.
Until then they are reported as skipped.
"""

import inspect

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective


def make_problem():
    """Return (problem, number_of_slots, battery_index) for a problem with a battery."""
    pytest.skip("PlanningProblem construction is not documented in the material provided")


def test_signature_takes_one_battery_index():
    # Documented signature: break_even_cost_per_level(self, battery: int).
    # This checks the interface only, not the result.
    parameters = inspect.signature(Objective.break_even_cost_per_level).parameters
    assert list(parameters) == ["self", "battery"]


def test_returns_one_value_per_slot():
    problem, number_of_slots, battery = make_problem()
    cost = Objective(problem).break_even_cost_per_level(battery)
    assert isinstance(cost, np.ndarray)
    # "per slot": one dimension, one entry for each slot
    assert cost.shape == (number_of_slots,)


def test_values_are_finite_amounts_in_eur():
    problem, _, battery = make_problem()
    cost = Objective(problem).break_even_cost_per_level(battery)
    # A plan's penalty is sum(level * value), so each value must be a finite number
    assert np.all(np.isfinite(cost))


# NOT SETTLED: the break-even penalty has no formula; which purchase price, charging power, slot duration, efficiencies, wear cost and later value of the stored energy enter it, and how are they combined?
