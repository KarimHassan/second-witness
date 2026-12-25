import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost

# The layout of battery_columns is not documented. Every cell therefore holds the same
# valid positive number (usable as a power or an efficiency), so that the tests do not
# depend on which row or column holds which parameter.


def cost(
    charge_price=1.0,
    best_uncovered=0.1,
    slot_hours=0.25,
    factor=1.0,
    battery=0,
):
    columns = np.full((64, 64), 0.9)
    return break_even_unit_cost(columns, battery, charge_price, best_uncovered, slot_hours, factor)


def test_penalty_is_finite_and_positive_when_future_price_is_below_break_even():
    # Any break-even price is at least the charge price (1.0) > 0.1, so the gap,
    # the slot energy and the factor are all positive.
    value = cost()
    assert np.isfinite(value)
    assert value > 0


def test_zero_factor_gives_zero_penalty():
    # energy * gap * 0 = 0
    assert cost(factor=0.0) == pytest.approx(0.0)


def test_penalty_is_proportional_to_factor():
    # energy * gap * 3 = 3 * (energy * gap * 1)
    assert cost(factor=3.0) == pytest.approx(3.0 * cost(factor=1.0))


def test_penalty_is_proportional_to_slot_length():
    # AC energy of a slot grows with its duration: E(0.02 h) = 2 * E(0.01 h)
    assert cost(slot_hours=0.02) == pytest.approx(2.0 * cost(slot_hours=0.01))


def test_penalty_falls_linearly_with_best_uncovered_price():
    # p(u) = E * factor * (break_even - u), so equal steps in u give equal drops
    low, middle, high = (cost(best_uncovered=u) for u in (0.0, 0.1, 0.2))
    assert low > middle > high
    assert low - middle == pytest.approx(middle - high)


def test_penalty_rises_with_charge_price():
    # A more expensive charge cannot break even at a lower price, whatever the loss formula
    assert cost(charge_price=2.0) > cost(charge_price=1.0)


def test_no_penalty_when_future_price_far_exceeds_break_even():
    # break_even is of order 1, far below 1000: the charge pays off, so there is no penalty
    assert cost(best_uncovered=1000.0) == pytest.approx(0.0)


def test_identical_batteries_get_identical_penalty():
    # Both batteries have the same parameters in every cell
    assert cost(battery=1) == pytest.approx(cost(battery=0))


# NOT SETTLED: the "price at which the stored energy breaks even" has no formula; which efficiencies (charge, discharge, inverter) and wear costs does it include?
# NOT SETTLED: the layout and units of battery_columns are not given; which entries hold the power and efficiencies of a battery, and what determines the slot's AC energy?
