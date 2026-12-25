import numpy as np
import pytest

from backend.services.paper_trading.autopilot_sizing import units


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (500.0, 100.0, 5.0),    # 500 / 100 = 5 exactly
        (1000.0, 30.0, 33.0),   # 1000 / 30 = 33.33..., 33 whole shares cost 990
        (999.0, 100.0, 9.0),    # 999 / 100 = 9.99, a 10th share would cost 1000 > 999
        (50.0, 100.0, 0.0),     # 50 / 100 = 0.5, not enough for one share
        (99.0, 100.0, 0.0),     # 99 / 100 = 0.99, not enough for one share
        (100.0, 100.0, 1.0),    # 100 / 100 = 1 exactly
        (1234.5, 0.5, 2469.0),  # 1234.5 / 0.5 = 2469 exactly
    ],
)
def test_whole_shares(amount, price, expected):
    assert units(amount, price, fractional=False) == expected


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (500.0, 100.0, 5.0),          # 500 / 100 = 5
        (100.0, 8.0, 12.5),           # 100 / 8 = 12.5
        (50.0, 100.0, 0.5),           # 50 / 100 = 0.5
        (1.0, 64.0, 0.015625),        # 1 / 64 = 0.015625, exactly six decimals
        (100.0, 3.0, 33.333333),      # 100 / 3 = 33.3333333..., six decimals
        (10.0, 3.0, 3.333333),        # 10 / 3 = 3.3333333..., six decimals
        (100.0, 30000.0, 0.003333),   # 100 / 30000 = 0.0033333333..., six decimals
    ],
)
def test_fractional_units(amount, price, expected):
    result = units(amount, price, fractional=True)
    assert result == pytest.approx(expected, rel=0, abs=1e-9)


@pytest.mark.parametrize("fractional", [True, False])
def test_returns_float(fractional):
    result = units(1000.0, 30.0, fractional=fractional)
    assert isinstance(result, float)


def test_whole_shares_are_integral_and_affordable():
    rng = np.random.default_rng(0)
    for _ in range(200):
        price = float(rng.integers(1, 1000))
        shares = int(rng.integers(0, 1000))
        extra = float(rng.integers(0, int(price)))
        amount = shares * price + extra  # 0 <= extra < price, so exactly `shares` are affordable
        assert units(amount, price, fractional=False) == float(shares)


def test_fractional_result_has_at_most_six_decimals():
    rng = np.random.default_rng(1)
    for _ in range(200):
        amount = float(rng.uniform(1.0, 10000.0))
        price = float(rng.uniform(1.0, 1000.0))
        result = units(amount, price, fractional=True)
        assert result == pytest.approx(round(result, 6), rel=0, abs=1e-10)
        # six-decimal result is within one step (1e-6) of amount / price
        assert abs(result - amount / price) <= 1e-6 + 1e-10


# NOT SETTLED: "six decimals" does not give the rounding direction (e.g. 1000 / 7 = 142.857142857...), so should fractional units be truncated to 142.857142, never exceeding amount, or rounded to nearest as 142.857143?
