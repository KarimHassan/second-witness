import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost

# The column layout of battery_columns is not documented. A square array of ones
# gives every property the same valid value for either indexing order.


def _penalty(charge_price=1.0, best_uncovered=0.0, slot_hours=1.0, factor=1.0):
    columns = np.ones((64, 64), dtype=float)
    return break_even_unit_cost(columns, 0, charge_price, best_uncovered, slot_hours, factor)


def test_returns_finite_float():
    result = _penalty()
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_positive_when_break_even_price_exceeds_future_price():
    # gap = break-even price (from a charge price of 1.0) - 0.0 > 0, so penalty > 0
    assert _penalty(charge_price=1.0, best_uncovered=0.0) > 0.0


def test_zero_when_future_price_far_exceeds_break_even_price():
    # gap = break-even price - 1e9 < 0: charging pays off, so penalty = 0
    assert _penalty(charge_price=1.0, best_uncovered=1e9) == pytest.approx(0.0)


@pytest.mark.parametrize("slot_hours", [0.25, 0.5, 2.0])
def test_proportional_to_slot_duration(slot_hours):
    # AC energy scales with duration: penalty(h) = h * penalty(1 h)
    expected = slot_hours * _penalty(slot_hours=1.0)
    assert _penalty(slot_hours=slot_hours) == pytest.approx(expected)


@pytest.mark.parametrize("factor", [0.0, 0.5, 3.0])
def test_proportional_to_break_even_factor(factor):
    # penalty(f) = f * penalty(1)
    expected = factor * _penalty(factor=1.0)
    assert _penalty(factor=factor) == pytest.approx(expected)


def test_linear_in_best_uncovered_price():
    # penalty = E * (P_be - best) * f, so equal price steps give equal decreases
    first = _penalty(best_uncovered=0.0) - _penalty(best_uncovered=0.1)
    second = _penalty(best_uncovered=0.1) - _penalty(best_uncovered=0.2)
    assert first > 0.0
    assert second == pytest.approx(first)


def test_does_not_modify_battery_columns():
    columns = np.ones((64, 64), dtype=float)
    break_even_unit_cost(columns, 0, 1.0, 0.0, 1.0, 1.0)
    np.testing.assert_array_equal(columns, np.ones((64, 64)))


# NOT SETTLED: layout of battery_columns is not given; which indices hold charge power, efficiencies and other properties, in what units and axis order?
# NOT SETTLED: the break-even price has no formula; which losses and costs turn charge_price into it, and are prices per Wh or per kWh?
