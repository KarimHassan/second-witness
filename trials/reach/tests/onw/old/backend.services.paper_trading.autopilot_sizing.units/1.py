import numpy as np
import pytest

from backend.services.paper_trading.autopilot_sizing import units


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (1000.0, 100.0, 10.0),  # 1000 / 100 = 10
        (1000.0, 300.0, 3.0),  # 1000 / 300 = 3.333..., 3 whole shares
        (299.0, 100.0, 2.0),  # 299 / 100 = 2.99, only 2 whole shares are paid for
        (99.0, 100.0, 0.0),  # 99 / 100 = 0.99, not enough for one share
        (100.0, 100.0, 1.0),  # 100 / 100 = 1
        (10.0, 2.5, 4.0),  # 10 / 2.5 = 4
        (1_000_000.0, 7.0, 142857.0),  # 1000000 / 7 = 142857.142857...
    ],
)
def test_whole_shares(amount, price, expected):
    assert units(amount, price, fractional=False) == expected


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (10.0, 4.0, 2.5),  # 10 / 4 = 2.5
        (1.0, 8.0, 0.125),  # 1 / 8 = 0.125
        (100.0, 3.0, 33.333333),  # 100 / 3 = 33.3333333..., six decimals
        (1000.0, 30000.0, 0.033333),  # 1000 / 30000 = 0.0333333333..., six decimals
        (1.0, 7.0, 0.142857),  # 1 / 7 = 0.142857142857..., six decimals
        (1.0, 1_000_000.0, 0.000001),  # 1 / 1000000 = 0.000001
        (500.0, 100.0, 5.0),  # 500 / 100 = 5
    ],
)
def test_fractional_units(amount, price, expected):
    result = units(amount, price, fractional=True)
    assert result == pytest.approx(expected, rel=0, abs=1e-9)


@pytest.mark.parametrize("fractional", [True, False])
def test_returns_float(fractional):
    # 1000 / 100 = 10, annotated return type is float
    result = units(1000.0, 100.0, fractional=fractional)
    assert isinstance(result, float)
    assert result == 10.0


def test_whole_shares_are_the_most_the_amount_pays_for():
    rng = np.random.default_rng(0)
    for _ in range(200):
        amount = int(rng.integers(1, 1_000_000))
        price = int(rng.integers(1, 5_000))
        # integer division gives the exact count of whole shares
        expected = amount // price
        assert units(float(amount), float(price), fractional=False) == expected


def test_fractional_units_match_quotient_to_six_decimals():
    rng = np.random.default_rng(1)
    for _ in range(200):
        amount = float(rng.uniform(1.0, 10_000.0))
        price = float(rng.uniform(1.0, 5_000.0))
        result = units(amount, price, fractional=True)
        # within one unit of the sixth decimal of amount / price
        assert abs(result - amount / price) <= 1e-6 + 1e-9
        # no digits beyond the sixth decimal
        assert result == pytest.approx(np.round(result, 6), rel=0, abs=1e-9)


# NOT SETTLED: the documentation gives six decimals for fractional units but no rounding direction; should the seventh decimal be truncated (never costing more than `amount`) or rounded to nearest?
