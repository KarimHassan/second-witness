import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost

# The column layout of battery_columns and the break-even price formula are not
# documented. These tests therefore check only relations stated in the text, not
# absolute values. A uniform square array gives the same parameter value for any
# column index and either axis order.


def _cost(charge_price=1.0, best_uncovered=0.1, slot_hours=1.0, factor=1.0):
    columns = np.full((64, 64), 0.9, dtype=float)
    return break_even_unit_cost(columns, 0, charge_price, best_uncovered, slot_hours, factor)


def test_returns_finite_float():
    result = _cost()
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_zero_factor_gives_zero():
    # energy * gap * 0 = 0
    assert _cost(factor=0.0) == pytest.approx(0.0)


def test_zero_slot_duration_gives_zero():
    # AC energy = power * 0 h = 0, so 0 * gap * factor = 0
    assert _cost(slot_hours=0.0) == pytest.approx(0.0)


@pytest.mark.parametrize("multiple", [0.5, 2.0, 3.0])
def test_proportional_to_factor(multiple):
    # energy * gap * (multiple * 1.0) = multiple * cost(1.0)
    assert _cost(factor=multiple) == pytest.approx(multiple * _cost(factor=1.0))


@pytest.mark.parametrize("hours", [0.25, 0.5, 2.0])
def test_proportional_to_slot_duration(hours):
    # (power * hours) * gap * factor = hours * cost(1 h)
    assert _cost(slot_hours=hours) == pytest.approx(hours * _cost(slot_hours=1.0))


def test_higher_uncovered_price_does_not_raise_penalty():
    # gap = break_even - best_uncovered shrinks as best_uncovered rises
    assert _cost(best_uncovered=0.2) <= _cost(best_uncovered=0.1) + 1e-12


def test_linear_in_price_gap_while_penalised():
    low = _cost(best_uncovered=0.0)
    middle = _cost(best_uncovered=0.1)
    high = _cost(best_uncovered=0.2)
    if high > 0:
        # energy * factor * 0.1 is the drop for each equal 0.1 price step
        assert low - middle == pytest.approx(middle - high)


# NOT SETTLED: the layout and units of battery_columns are undocumented, so which columns give charge power and efficiency, and how is the AC energy calculated from them?
# NOT SETTLED: no formula is given for the break-even price or for when a slot "cannot be penalised", so how are both defined, and is a negative gap clipped to 0?
