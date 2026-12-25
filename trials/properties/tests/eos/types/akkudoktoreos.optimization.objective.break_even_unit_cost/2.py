import numpy as np
import pytest

from akkudoktoreos.optimization.objective import break_even_unit_cost

# The layout of battery_columns is not documented. A square array holding one
# value everywhere gives the same entries for either axis order and any column
# index, so no test relies on a particular layout.
COLUMNS = np.full((32, 32), 0.9)


def cost(charge_price=1.0, best_uncovered=0.1, slot_hours=1.0, factor=1.0, battery=0):
    return break_even_unit_cost(
        COLUMNS, battery, charge_price, best_uncovered, slot_hours, factor
    )


def positive_base(**kwargs):
    """Return a penalised value, or skip if the stand-in columns cannot be penalised."""
    value = cost(**kwargs)
    if value == 0:
        pytest.skip("stand-in battery columns give no penalty; proportionality is untestable")
    return value


def test_returns_finite_scalar():
    value = cost()
    assert np.ndim(value) == 0
    assert np.isfinite(value)


def test_penalty_is_not_negative_when_charging_is_expensive():
    assert cost(charge_price=1.0, best_uncovered=0.0) >= 0.0


def test_no_penalty_when_future_price_far_exceeds_break_even():
    # The future price (1e9) repays a charge price of 0.1, so the penalty is 0
    assert cost(charge_price=0.1, best_uncovered=1e9) == 0.0


def test_zero_factor_gives_zero():
    # energy * gap * 0 = 0
    assert cost(factor=0.0) == pytest.approx(0.0)


def test_zero_slot_length_gives_zero():
    # AC energy over 0 h is 0, and 0 * gap * factor = 0
    assert cost(slot_hours=0.0) == pytest.approx(0.0)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_penalty_is_proportional_to_factor(factor):
    base = positive_base(factor=1.0)
    # energy * gap * factor = base * factor
    assert cost(factor=factor) == pytest.approx(base * factor)


@pytest.mark.parametrize("hours", [0.25, 0.5, 2.0])
def test_penalty_is_proportional_to_slot_energy(hours):
    base = positive_base(slot_hours=1.0)
    # AC energy scales with slot length: base * hours / 1 h
    assert cost(slot_hours=hours) == pytest.approx(base * hours)


def test_penalty_is_linear_in_the_price_gap():
    at_0 = positive_base(best_uncovered=0.0)
    at_1 = cost(best_uncovered=0.1)
    at_2 = cost(best_uncovered=0.2)
    # gap = break_even - best, so equal steps of 0.1 in best remove equal amounts
    assert at_0 > at_1 > at_2
    assert at_0 - at_1 == pytest.approx(at_1 - at_2)


# NOT SETTLED: the layout and units of battery_columns are not given, so AC energy has no testable value; which entries hold charge power and efficiencies, and in what units?
# NOT SETTLED: the break-even price has no formula and the price unit is not stated; how is it computed from charge_price and the battery's losses or costs, and are prices per Wh or per kWh?
