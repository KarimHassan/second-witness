import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost


# The column layout of battery_columns is not documented. Every entry of a large
# square array is set to 1.0, so any row or column lookup reads the same value.
# Only relations between results are tested, never an absolute EUR amount.
# The "> 0" guards stop the relations from passing trivially on 0 == 0. A guard
# failure may mean this stand-in array does not describe a penalisable battery.
def _cost(charge_price=0.40, best_uncovered=0.10, slot_hours=0.25, factor=1.0):
    columns = np.full((64, 64), 1.0)
    return break_even_unit_cost(columns, 0, charge_price, best_uncovered, slot_hours, factor)


def _positive_base():
    base = _cost()
    assert base > 0.0  # break-even price is at least 0.40, above the future price 0.10
    return base


def test_zero_factor_gives_zero_penalty():
    # energy * gap * 0 = 0
    assert _cost(factor=0.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_penalty_is_proportional_to_factor(factor):
    base = _positive_base()
    # energy * gap * factor = base * factor
    assert _cost(factor=factor) == pytest.approx(base * factor)


def test_penalty_is_proportional_to_slot_duration():
    base = _positive_base()
    # twice the slot duration gives twice the AC energy: base * 2
    assert _cost(slot_hours=0.50) == pytest.approx(base * 2.0)


def test_penalty_is_linear_in_best_uncovered_price():
    low = _cost(best_uncovered=0.05)
    mid = _cost(best_uncovered=0.10)
    high = _cost(best_uncovered=0.15)
    assert low > mid > high > 0.0
    # equal price steps of 0.05 change the gap equally: low - mid = mid - high
    assert low - mid == pytest.approx(mid - high)


def test_higher_charge_price_raises_penalty():
    base = _positive_base()
    # a higher charge price raises the break-even price, so the gap grows
    assert _cost(charge_price=0.50) > base


def test_no_penalty_when_future_price_far_exceeds_break_even():
    # future price 1000 is far above the break-even price of 0.40 energy, so no penalty: 0
    assert _cost(best_uncovered=1000.0) == pytest.approx(0.0, abs=1e-12)


# NOT SETTLED: the layout of battery_columns is not given, so which entries hold charge power, efficiency and any limits, and in which units?
# NOT SETTLED: the break-even price has no formula and the price unit is not stated, so how do charge_price and battery losses or wear determine it, and are prices per Wh or per kWh?
