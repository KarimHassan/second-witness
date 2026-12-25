import math

import numpy as np
import pytest

from src.quantlib.options import bs_price


def N(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_atm_call_reference_value():
    # d1 = (ln(1) + (0.05 + 0.5*0.2^2)*1) / 0.2 = 0.35; d2 = 0.15
    # 100*N(0.35) - 100*e^-0.05*N(0.15) = 63.683065 - 53.232482 = 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "call") == pytest.approx(10.450584, abs=1e-5)


def test_atm_put_reference_value():
    # put = call - S + K*e^-rT = 10.450584 - 100 + 95.122942 = 5.573526
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "put") == pytest.approx(5.573526, abs=1e-5)


def test_docstring_example():
    # documented result: 10.45
    assert round(bs_price(100, 100, 1.0, 0.05, 0.2, "call"), 2) == 10.45


@pytest.mark.parametrize("option_type, expected", [("call", 4.759422), ("put", 0.808599)])
def test_short_dated_itm_call_otm_put(option_type, expected):
    # d1 = (ln(42/40) + (0.1 + 0.02)*0.5) / (0.2*sqrt(0.5)) = 0.769263
    # d2 = d1 - 0.141421 = 0.627841; K*e^-rT = 40*e^-0.05 = 38.049177
    # call = 42*N(d1) - 38.049177*N(d2) = 4.759422
    # put = 38.049177*N(-d2) - 42*N(-d1) = 0.808599
    assert bs_price(42, 40, 0.5, 0.1, 0.2, option_type) == pytest.approx(expected, abs=1e-5)


def test_call_with_dividend_yield():
    # d1 = (0 + (0.05 - 0.02 + 0.02)*1) / 0.2 = 0.25; d2 = 0.05
    # call = 100*e^-0.02*N(0.25) - 100*e^-0.05*N(0.05)
    expected = 100 * math.exp(-0.02) * N(0.25) - 100 * math.exp(-0.05) * N(0.05)
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "call", q=0.02) == pytest.approx(expected, abs=1e-8)


def test_put_with_dividend_yield():
    # d1 = 0.25; d2 = 0.05
    # put = 100*e^-0.05*N(-0.05) - 100*e^-0.02*N(-0.25)
    expected = 100 * math.exp(-0.05) * N(-0.05) - 100 * math.exp(-0.02) * N(-0.25)
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "put", q=0.02) == pytest.approx(expected, abs=1e-8)


def test_negative_rate():
    # r=-0.01, sigma=0.2, T=1: d1 = (-0.01 + 0.02)/0.2 = 0.05; d2 = -0.15
    # call = 100*N(0.05) - 100*e^0.01*N(-0.15)
    expected = 100 * N(0.05) - 100 * math.exp(0.01) * N(-0.15)
    assert bs_price(100, 100, 1.0, -0.01, 0.2) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("S, K, T, r, sigma, q", [
    (100, 110, 0.25, 0.03, 0.4, 0.0),
    (80, 60, 3.0, 0.07, 0.15, 0.04),
    (50, 55, 2.0, -0.005, 0.3, 0.01),
])
def test_put_call_parity(S, K, T, r, sigma, q):
    call = bs_price(S, K, T, r, sigma, "call", q=q)
    put = bs_price(S, K, T, r, sigma, "put", q=q)
    # C - P = S*e^-qT - K*e^-rT
    expected = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert call - put == pytest.approx(expected, abs=1e-8)


def test_default_option_type_is_call():
    # same as the ATM call: 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2) == pytest.approx(10.450584, abs=1e-5)


def test_default_dividend_yield_is_zero():
    # omitted q means q = 0, so the ATM call is 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "call") == pytest.approx(
        bs_price(100, 100, 1.0, 0.05, 0.2, "call", q=0.0), abs=1e-12
    )


@pytest.mark.parametrize("option_type, expected", [
    ("CALL", 10.450584),
    ("Call", 10.450584),
    ("PUT", 5.573526),
    ("Put", 5.573526),
])
def test_option_type_case_insensitive(option_type, expected):
    # ATM values: call = 10.450584, put = 5.573526
    assert bs_price(100, 100, 1.0, 0.05, 0.2, option_type) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("S, K, option_type, expected", [
    (120, 100, "call", 20.0),  # max(120 - 100, 0) = 20
    (80, 100, "call", 0.0),    # max(80 - 100, 0) = 0
    (80, 100, "put", 20.0),    # max(100 - 80, 0) = 20
    (120, 100, "put", 0.0),    # max(100 - 120, 0) = 0
])
def test_expired_returns_intrinsic(S, K, option_type, expected):
    price = bs_price(S, K, 0.0, 0.05, 0.2, option_type, q=0.03)
    assert price == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("sigma", [0.0, -0.2])
@pytest.mark.parametrize("K, option_type, expected", [
    # S*e^-qT = 100*e^-0.04 = 96.078944
    (90, "call", 14.643576),   # 96.078944 - 90*e^-0.1 (81.435368)
    (90, "put", 0.0),          # max(81.435368 - 96.078944, 0)
    (120, "call", 0.0),        # max(96.078944 - 108.580490, 0)
    (120, "put", 12.501546),   # 120*e^-0.1 (108.580490) - 96.078944
])
def test_non_positive_vol_discounted_forward_intrinsic(sigma, K, option_type, expected):
    price = bs_price(100, K, 2.0, 0.05, sigma, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-5)


def test_zero_vol_uses_forward_not_spot_moneyness():
    # spot 100 < strike 102, but 100 - 102*e^-0.05 = 100 - 97.025401 = 2.974599
    assert bs_price(100, 102, 1.0, 0.05, 0.0, "call") == pytest.approx(2.974599, abs=1e-5)


@pytest.mark.parametrize("T", [1.0, 0.0])
def test_invalid_option_type_raises(T):
    with pytest.raises(ValueError):
        bs_price(100, 100, T, 0.05, 0.2, "straddle")
