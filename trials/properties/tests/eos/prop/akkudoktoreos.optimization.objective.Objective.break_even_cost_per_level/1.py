# INCOMPLETE: every test here is SKIPPED until make_problem() is filled in.
# This file is currently NOT evidence that break_even_cost_per_level is correct.
# The outline does not show how to build a PlanningProblem (or its batteries,
# prices and slots), and I could not inspect the library. I have not invented
# those constructors. No test has been run.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective

N_SLOTS = 24
BATTERY = 0


def make_problem(import_price: np.ndarray):
    """Return a PlanningProblem for these tests. To be completed.

    Requirements:
    - one slot per entry of import_price, used as that slot's grid import price;
    - one battery at index 0 that may charge from the grid, with positive
      maximum charge power and capacity, and round-trip efficiency below 1;
    - every other input identical between calls.
    """
    pytest.skip("make_problem() is not implemented: PlanningProblem construction is unknown")


def break_even(import_price: np.ndarray) -> np.ndarray:
    objective = Objective(make_problem(import_price))
    return np.asarray(objective.break_even_cost_per_level(BATTERY), dtype=float)


def test_returns_one_finite_value_per_slot():
    result = break_even(np.linspace(0.10, 0.40, N_SLOTS))

    # "per slot": 24 price slots give 24 values
    assert result.shape == (N_SLOTS,)
    assert np.all(np.isfinite(result))


def test_penalty_is_not_negative():
    result = break_even(np.linspace(0.10, 0.40, N_SLOTS))

    # Holds for any break-even formula under the documented meaning "penalty":
    # it may be zero when charging pays off, but it is not a reward.
    assert np.all(result >= 0.0)


def test_clearly_different_prices_change_the_result():
    cheap = break_even(np.full(N_SLOTS, 0.10))
    expensive = break_even(np.full(N_SLOTS, 0.50))

    # With flat prices and losses, grid charging cannot pay off by shifting
    # energy. The money lost scales with the price, whatever the exact formula.
    assert not np.allclose(cheap, expensive)
    # Total penalty must not fall when every price is five times as high.
    assert expensive.sum() > cheap.sum()


def test_raising_one_slot_price_does_not_lower_its_penalty():
    base_price = np.full(N_SLOTS, 0.20)
    raised_price = base_price.copy()
    raised_price[5] = 0.60

    base = break_even(base_price)
    raised = break_even(raised_price)

    # Buying in slot 5 became dearer and nothing made charging there more useful,
    # so its break-even penalty cannot decrease.
    assert raised[5] >= base[5] - 1e-12


# NOT SETTLED: the break-even formula is not given (reference value of the stored energy, treatment of charge and discharge losses, wear and fees); which calculation defines the penalty of a slot?
# NOT SETTLED: "level 1.0" does not say which power or energy it stands for (battery or inverter limit, AC or DC side, any state-of-charge limit); how much energy does level 1.0 buy in one slot?
