import math

import numpy as np
import pytest

from src.quantlib.options import bs_price


def test_documented_example():
    # d1 = (ln(1) + (0.05 + 0.02) * 1) / 0.2 = 0.35; d2 = 0.15
    # 100*N(0.35) - 100*e^-0.05*N(0.15) = 63.683065 - 53.232482 = 10.450584
    assert round(bs_price(100, 100, 1.0, 0.05, 0.2, "call"), 2) == 10.45


def test_atm_call_value():
    # 100*0.6368306512 - 95.12294245*0.5596176924 = 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "call") == pytest.approx(10.450584, abs=1e-5)


def test_atm_put_value():
    # 95.12294245*N(-0.15) - 100*N(-0.35)
    # = 95.12294245*0.4403823076 - 100*0.3631693488 = 5.573526
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "put") == pytest.approx(5.573526, abs=1e-5)


def test_call_with_dividend_yield():
    # d1 = (0.05 - 0.02 + 0.02) / 0.2 = 0.25; d2 = 0.05
    # 100*e^-0.02*N(0.25) - 100*e^-0.05*N(0.05) = 58.685115 - 49.458110 = 9.227006
    price = bs_price(100, 100, 1.0, 0.05, 0.2, "call", q=0.02)
    assert price == pytest.approx(9.227006, abs=1e-4)


def test_put_with_dividend_yield():
    # parity: 9.227006 - 100*e^-0.02 + 100*e^-0.05
    # = 9.227006 - 98.019867 + 95.122942 = 6.330081
    price = bs_price(100, 100, 1.0, 0.05, 0.2, "put", q=0.02)
    assert price == pytest.approx(6.330081, abs=1e-4)


@pytest.mark.parametrize(
    "option_type, expected",
    [
        # d1 = (ln(42/40) + (0.1 + 0.02)*0.5) / (0.2*sqrt(0.5)) = 0.7693; d2 = 0.6278
        # call = 42*N(0.7693) - 40*e^-0.05*N(0.6278) = 4.76
        ("call", 4.76),
        # put = 40*e^-0.05*N(-0.6278) - 42*N(-0.7693) = 0.81
        ("put", 0.81),
    ],
)
def test_non_unit_maturity(option_type, expected):
    price = bs_price(42, 40, 0.5, 0.1, 0.2, option_type)
    assert price == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("S", [60.0, 100.0, 150.0])
@pytest.mark.parametrize("T", [0.1, 1.0, 3.0])
@pytest.mark.parametrize("r", [-0.01, 0.05])
def test_put_call_parity(S, T, r):
    K, sigma, q = 100.0, 0.3, 0.03
    call = bs_price(S, K, T, r, sigma, "call", q=q)
    put = bs_price(S, K, T, r, sigma, "put", q=q)
    # C - P = S*e^(-qT) - K*e^(-rT)
    expected = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert call - put == pytest.approx(expected, abs=1e-8)


def test_default_option_type_is_call():
    # same inputs as the ATM call: 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2) == pytest.approx(10.450584, abs=1e-5)


def test_default_dividend_yield_is_zero():
    # omitting q must equal q = 0
    assert bs_price(100, 90, 1.0, 0.05, 0.2, "put") == pytest.approx(
        bs_price(100, 90, 1.0, 0.05, 0.2, "put", q=0.0), abs=1e-12
    )


@pytest.mark.parametrize(
    "variant, expected",
    [
        # ATM call = 10.450584; ATM put = 5.573526
        ("CALL", 10.450584),
        ("Call", 10.450584),
        ("PUT", 5.573526),
        ("Put", 5.573526),
    ],
)
def test_option_type_case_insensitive(variant, expected):
    price = bs_price(100, 100, 1.0, 0.05, 0.2, variant)
    assert price == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("bad", ["straddle", "c_option", "forward"])
def test_invalid_option_type_raises(bad):
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, bad)


@pytest.mark.parametrize("T", [0.0, -0.5])
@pytest.mark.parametrize(
    "S, option_type, expected",
    [
        (120.0, "call", 20.0),  # max(120 - 100, 0) = 20
        (80.0, "call", 0.0),    # max(80 - 100, 0) = 0
        (80.0, "put", 20.0),    # max(100 - 80, 0) = 20
        (120.0, "put", 0.0),    # max(100 - 120, 0) = 0
    ],
)
def test_expired_returns_intrinsic(T, S, option_type, expected):
    price = bs_price(S, 100.0, T, 0.05, 0.2, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("sigma", [0.0, -0.2])
@pytest.mark.parametrize(
    "K, option_type, expected",
    [
        # 100*e^-0.02 - 90*e^-0.05 = 98.019867 - 85.610648 = 12.409219
        (90.0, "call", 12.409219),
        # 110*e^-0.05 - 100*e^-0.02 = 104.635237 - 98.019867 = 6.615369
        (110.0, "put", 6.615369),
        # max(98.019867 - 104.635237, 0) = 0
        (110.0, "call", 0.0),
        # max(85.610648 - 98.019867, 0) = 0
        (90.0, "put", 0.0),
    ],
)
def test_non_positive_volatility(sigma, K, option_type, expected):
    price = bs_price(100.0, K, 1.0, 0.05, sigma, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-5)


def test_call_price_increases_with_volatility():
    # vega of a European option is positive
    prices = [bs_price(100, 100, 1.0, 0.05, s) for s in (0.1, 0.2, 0.4, 0.8)]
    assert np.all(np.diff(prices) > 0)
