# IMPORTANT: these tests are NOT evidence of correctness yet. As written, every one SKIPS.
# The outline does not show how to construct a PlanningProblem, and I have not guessed its
# fields. Fill in build_problem() below, then run the file. A skipped test is not a passed test.
#
# The documentation gives no formula for the break-even penalty, so these tests check
# only properties of it, not its value.

import numpy as np
import pytest

from akkudoktoreos.optimization.objective import Objective

SLOTS = 8
BATTERY = 0


def build_problem(price_eur_per_wh: np.ndarray, max_charge_w: float):
    """Return a PlanningProblem for the given inputs.

    Required setup:
    - len(price_eur_per_wh) slots, with that grid import price in each slot
    - one battery (index 0) that can charge from the grid at max_charge_w at level 1.0,
      with charge and discharge efficiency 0.9, part full, and no periodic full charge
    - constant household load of 1000 W, no PV, no vehicle, no thermal device
    - zero feed-in tariff
    """
    pytest.skip("build_problem() is not implemented: PlanningProblem constructor was not provided")


def penalty(price, max_charge_w=2000.0):
    problem = build_problem(np.asarray(price, dtype=float), max_charge_w)
    return np.asarray(Objective(problem).break_even_cost_per_level(BATTERY), dtype=float)


def expensive_first_slot(first_price=0.0004):
    price = np.full(SLOTS, 0.0001)
    price[0] = first_price
    return price


def test_one_finite_value_per_slot():
    result = penalty(expensive_first_slot())
    # "per slot": 8 input slots give 8 values
    assert result.shape == (SLOTS,)
    assert np.all(np.isfinite(result))


def test_penalty_is_not_negative():
    result = penalty(expensive_first_slot())
    # A penalty is a cost added to a plan, so it cannot reward grid charging.
    assert np.all(result >= 0.0)


def test_charging_before_much_cheaper_slots_is_penalised():
    result = penalty(expensive_first_slot())
    # Buying at 0.0004 EUR/Wh, when all later energy costs 0.0001 EUR/Wh and storage
    # has losses, cannot break even under any definition of break-even.
    assert result[0] > 0.0


def test_penalty_grows_with_the_price_of_its_slot():
    lower = penalty(expensive_first_slot(0.0004))
    higher = penalty(expensive_first_slot(0.0008))
    # Only the purchase price of slot 0 rises. The value of using the energy later is
    # unchanged, so the shortfall against break-even must increase.
    assert higher[0] > lower[0]


def test_penalty_does_not_fall_with_more_charge_power():
    small = penalty(expensive_first_slot(), max_charge_w=1000.0)
    large = penalty(expensive_first_slot(), max_charge_w=2000.0)
    # Level 1.0 means more power, so at least as much energy is bought at a loss.
    # A limit from battery capacity may make both equal, but never reverses the order.
    assert large[0] >= small[0]


def test_repeated_calls_give_the_same_values():
    problem = build_problem(expensive_first_slot(), 2000.0)
    objective = Objective(problem)
    first = np.array(objective.break_even_cost_per_level(BATTERY), copy=True)
    second = objective.break_even_cost_per_level(BATTERY)
    # A query on a prepared objective has no reason to change between identical calls.
    np.testing.assert_allclose(second, first)


# NOT SETTLED: "break-even" has no formula; which later value (future prices, terminal value, feed-in) and which losses and wear costs must a grid-charged Wh recover?
# NOT SETTLED: is the penalty zero for a slot where grid charging pays off, and is "level 1.0" based on power drawn from the grid or power stored in the battery?
