import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost

# The layout of battery_columns is not documented. Every entry therefore has the
# same value, so no test depends on which row or column holds which quantity.
# 0.9 is a plausible efficiency and a positive value for any size or power.
COLUMNS = np.full((64, 64), 0.9)


def penalty(charge_price=0.0003, best_uncovered=0.0001, slot_hours=1.0, factor=1.0):
    return break_even_unit_cost(COLUMNS, 0, charge_price, best_uncovered, slot_hours, factor)


def test_positive_and_finite_when_break_even_exceeds_best_future_price():
    # Losses cannot make stored energy break even below its purchase price:
    # break-even >= 0.0003 > 0.0001, so energy * gap * factor > 0.
    result = penalty()
    assert np.isfinite(result)
    assert result > 0


def test_proportional_to_slot_length():
    # AC energy = power * slot_hours, so a slot 4 times longer costs 4 times as much.
    # expected = 4 * penalty(0.25 h)
    assert penalty(slot_hours=1.0) == pytest.approx(4 * penalty(slot_hours=0.25))


def test_proportional_to_break_even_factor():
    # The documentation says "times the factor": expected = 2.5 * penalty(factor 1).
    assert penalty(factor=2.5) == pytest.approx(2.5 * penalty(factor=1.0))


def test_zero_factor_gives_zero_penalty():
    # energy * gap * 0 = 0
    assert penalty(factor=0.0) == pytest.approx(0.0, abs=1e-12)


def test_falls_linearly_as_best_uncovered_price_rises():
    # The gap is (break-even - best_uncovered) and stays positive below 0.0003.
    # Equal price steps must therefore give equal decreases.
    low = penalty(best_uncovered=0.0)
    middle = penalty(best_uncovered=0.0001)
    high = penalty(best_uncovered=0.0002)
    assert low > middle > high > 0
    assert low - middle == pytest.approx(middle - high)


def test_rises_linearly_with_charge_price():
    # The break-even price is the charge price divided by an efficiency, possibly
    # plus a constant cost, so equal price steps give equal increases.
    low = penalty(charge_price=0.0002)
    middle = penalty(charge_price=0.0003)
    high = penalty(charge_price=0.0004)
    assert 0 < low < middle < high
    assert high - middle == pytest.approx(middle - low)


def test_no_penalty_when_future_price_far_exceeds_break_even():
    # The gap is negative here. A penalty must not turn into a reward, so it is 0.
    assert penalty(best_uncovered=1.0e9) == pytest.approx(0.0, abs=1e-12)


# NOT SETTLED: the layout and units of battery_columns are not given; which rows or columns hold the charge power and other battery values used at level 1.0?
# NOT SETTLED: the break-even price has no formula; which losses (AC/DC conversion, charging, discharging) and costs such as battery wear does it include?
