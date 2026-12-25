import numpy as np
import pytest

from backend.services.paper_trading.autopilot_sizing import units


def approx(value):
    # Tolerance far below one unit in the sixth decimal (1e-6).
    return pytest.approx(value, rel=0, abs=1e-9)


def test_whole_shares_exact_division():
    # 1000 / 250 = 4
    assert units(1000.0, 250.0, fractional=False) == 4


def test_whole_shares_drops_the_part_share():
    # 1000 / 300 = 3.333... -> 3 whole shares
    assert units(1000.0, 300.0, fractional=False) == 3


def test_whole_shares_never_rounds_up_to_an_unaffordable_share():
    # 1999 / 1000 = 1.999 -> only 1 whole share is bought
    assert units(1999.0, 1000.0, fractional=False) == 1


def test_whole_shares_amount_below_price():
    # 99 / 100 = 0.99 -> 0 whole shares
    assert units(99.0, 100.0, fractional=False) == 0


def test_whole_shares_with_fractional_price():
    # 100 / 12.5 = 8
    assert units(100.0, 12.5, fractional=False) == 8


def test_whole_shares_large_amount():
    # 1_000_000 / 7 = 142857.142857... -> 142857
    assert units(1_000_000.0, 7.0, fractional=False) == 142857


def test_fractional_exact_value():
    # 100 / 8 = 12.5
    assert units(100.0, 8.0, fractional=True) == approx(12.5)


def test_fractional_exactly_six_decimals():
    # 1000 / 64000 = 0.015625
    assert units(1000.0, 64000.0, fractional=True) == approx(0.015625)


def test_fractional_repeating_value_is_cut_to_six_decimals():
    # 100 / 3 = 33.333333333... -> 33.333333
    assert units(100.0, 3.0, fractional=True) == approx(33.333333)


def test_fractional_small_quantity():
    # 100 / 30000 = 0.003333333... -> 0.003333
    assert units(100.0, 30000.0, fractional=True) == approx(0.003333)


def test_fractional_non_terminating_value():
    # 100 / 7 = 14.2857142857... -> 14.285714
    assert units(100.0, 7.0, fractional=True) == approx(14.285714)


def test_fractional_amount_below_price():
    # 25 / 100 = 0.25
    assert units(25.0, 100.0, fractional=True) == approx(0.25)


@pytest.mark.parametrize(
    "fractional, expected",
    [
        (False, 2.0),  # floor(500 / 200 = 2.5) = 2
        (True, 2.5),   # 500 / 200 = 2.5
    ],
)
def test_numpy_float_inputs(fractional, expected):
    result = units(np.float64(500.0), np.float64(200.0), fractional=fractional)
    assert result == approx(expected)


# NOT SETTLED: "six decimals" does not give the rounding direction (2 / 3 could be 0.666666 or 0.666667), so should fractional quantities be truncated so the cost never exceeds `amount`, or rounded to nearest?
