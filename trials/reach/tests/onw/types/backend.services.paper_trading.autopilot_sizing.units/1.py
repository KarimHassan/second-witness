import numpy as np
import pytest

from backend.services.paper_trading.autopilot_sizing import units


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (1000.0, 100.0, 10.0),  # 1000 / 100 = 10 exactly
        (1000.0, 300.0, 3.0),   # 1000 / 300 = 3.333..., so 3 whole shares
        (1000.0, 350.0, 2.0),   # 1000 / 350 = 2.857..., a third share is not affordable
        (199.99, 100.0, 1.0),   # 199.99 / 100 = 1.9999, a second share is not affordable
        (50.0, 100.0, 0.0),     # 50 / 100 = 0.5, no whole share
        (99.0, 100.0, 0.0),     # 99 / 100 = 0.99, no whole share
        (100.0, 100.0, 1.0),    # 100 / 100 = 1 exactly
    ],
)
def test_whole_shares(amount, price, expected):
    assert units(amount, price, fractional=False) == expected


@pytest.mark.parametrize(
    "amount, price, expected",
    [
        (100.0, 8.0, 12.5),           # 100 / 8 = 12.5 exactly
        (50.0, 100.0, 0.5),           # 50 / 100 = 0.5 exactly
        (1.0, 64.0, 0.015625),        # 1 / 64 = 0.015625, exactly six decimals
        (1.0, 3.0, 0.333333),         # 1 / 3 = 0.3333333..., six decimals
        (100.0, 7.0, 14.285714),      # 100 / 7 = 14.2857142857..., six decimals
        (1000.0, 30000.0, 0.033333),  # 1000 / 30000 = 0.0333333..., six decimals
        (25.0, 50000.0, 0.0005),      # 25 / 50000 = 0.0005 exactly
    ],
)
def test_fractional_units_have_six_decimals(amount, price, expected):
    result = units(amount, price, fractional=True)
    assert result == pytest.approx(expected, rel=0, abs=1e-9)


def test_fractional_flag_changes_result():
    # 250 / 100 = 2.5: whole shares give 2, fractional gives 2.5
    assert units(250.0, 100.0, fractional=False) == 2.0
    assert units(250.0, 100.0, fractional=True) == pytest.approx(2.5, rel=0, abs=1e-9)


@pytest.mark.parametrize("fractional", [True, False])
def test_returns_float(fractional):
    # 500 / 100 = 5; the signature declares a float return
    result = units(500.0, 100.0, fractional=fractional)
    assert isinstance(result, float)
    assert result == 5.0


def test_whole_share_results_are_integral_and_affordable():
    rng = np.random.default_rng(0)
    for _ in range(200):
        price = float(rng.integers(1, 500))
        shares = int(rng.integers(0, 1000))
        # remainder of half a price keeps the quotient at shares + 0.5
        amount = shares * price + price / 2
        assert units(amount, price, fractional=False) == float(shares)

# NOT SETTLED: rounding at the sixth decimal for fractional units, should the result be truncated so the cost never exceeds `amount`, or rounded to nearest?
