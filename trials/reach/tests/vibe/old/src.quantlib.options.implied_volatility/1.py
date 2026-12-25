import math

import numpy as np
import pytest

from src.quantlib.options import implied_volatility


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sigma, option_type="call", q=0.0):
    # Black-Scholes with continuous dividend yield:
    # d1 = (ln(S/K) + (r - q + sigma^2/2) T) / (sigma sqrt(T)), d2 = d1 - sigma sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * math.exp(-q * T) * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * math.exp(-q * T) * _cdf(-d1)


def test_textbook_call():
    # S=42, K=40, r=0.1, T=0.5, sigma=0.2: d1=0.7693, d2=0.6278
    # call = 42*N(d1) - 40*exp(-0.05)*N(d2) = 4.759422
    result = implied_volatility(4.759422, 42.0, 40.0, 0.5, 0.1)
    assert result == pytest.approx(0.2, abs=1e-5)


def test_textbook_put():
    # Same inputs: put = 40*exp(-0.05)*N(-d2) - 42*N(-d1) = 0.808599
    result = implied_volatility(0.808599, 42.0, 40.0, 0.5, 0.1, option_type="put")
    assert result == pytest.approx(0.2, abs=1e-5)


def test_at_the_money_zero_rate():
    # d1=0.1, d2=-0.1: price = 100*(N(0.1) - N(-0.1)) = 7.965567
    result = implied_volatility(7.965567, 100.0, 100.0, 1.0, 0.0)
    assert result == pytest.approx(0.2, abs=1e-5)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.08, 0.25, 0.8, 1.5])
@pytest.mark.parametrize("K", [85.0, 100.0, 115.0])
def test_round_trip_with_dividend_yield(option_type, sigma, K):
    # market price = Black-Scholes(sigma), so the expected result is sigma
    price = _bs(100.0, K, 1.0, 0.05, sigma, option_type, q=0.02)
    result = implied_volatility(
        price, 100.0, K, 1.0, 0.05, option_type=option_type, q=0.02, tol=1e-10
    )
    assert result == pytest.approx(sigma, abs=1e-5)


def test_short_expiry_at_the_money():
    # T = 7/365, sigma = 0.3; at the money, so the price identifies sigma
    price = _bs(100.0, 100.0, 7 / 365, 0.03, 0.3)
    result = implied_volatility(price, 100.0, 100.0, 7 / 365, 0.03, tol=1e-10)
    assert result == pytest.approx(0.3, abs=1e-6)


def test_result_reprices_within_tolerance():
    # market price 12.0 lies inside (100 - 95*exp(-0.04) = 8.73, 100)
    result = implied_volatility(12.0, 100.0, 95.0, 1.0, 0.04, tol=1e-8)
    assert np.isfinite(result)
    assert _bs(100.0, 95.0, 1.0, 0.04, result) == pytest.approx(12.0, abs=2e-8)


@pytest.mark.parametrize("max_iter", [0, 1])
def test_bisection_fallback_when_newton_is_exhausted(max_iter):
    # price = Black-Scholes(sigma=0.45); bisection must still recover 0.45
    price = _bs(100.0, 120.0, 0.75, 0.02, 0.45)
    result = implied_volatility(
        price, 100.0, 120.0, 0.75, 0.02, tol=1e-9, max_iter=max_iter
    )
    assert result == pytest.approx(0.45, abs=1e-5)


@pytest.mark.parametrize("option_type", ["CALL", "Call", "PUT", "Put"])
def test_option_type_is_case_insensitive(option_type):
    price = _bs(100.0, 105.0, 0.5, 0.03, 0.35, option_type.lower())  # sigma = 0.35
    result = implied_volatility(price, 100.0, 105.0, 0.5, 0.03, option_type=option_type)
    assert result == pytest.approx(0.35, abs=1e-5)


def test_deep_in_the_money_short_call_is_unidentified():
    # intrinsic = 100 - 50 = 50 (r=0); time value at sigma=0.2 is
    # far below double precision, so the quote carries no volatility information
    result = implied_volatility(50.0, 100.0, 50.0, 20 / 365, 0.0)
    assert math.isnan(result)


def test_deep_in_the_money_short_put_is_unidentified():
    # intrinsic = 100 - 50 = 50 (r=0); ln(S/K) = -0.693, time value negligible
    result = implied_volatility(50.0, 50.0, 100.0, 20 / 365, 0.0, option_type="put")
    assert math.isnan(result)


@pytest.mark.parametrize(
    "price, S, K, option_type, q",
    [
        # call below intrinsic: 100 - 50*exp(-0.05) = 52.44
        (50.0, 100.0, 50.0, "call", 0.0),
        # put below intrinsic: 150*exp(-0.05) - 100 = 42.68
        (40.0, 100.0, 150.0, "put", 0.0),
        # call above S*exp(-qT) = 100
        (101.0, 100.0, 100.0, "call", 0.0),
        # call above S*exp(-qT) = 100*exp(-0.1) = 90.48
        (95.0, 100.0, 100.0, "call", 0.1),
        # put above K*exp(-rT) = 100*exp(-0.05) = 95.12
        (96.0, 100.0, 100.0, "put", 0.0),
    ],
)
def test_price_outside_no_arbitrage_interval_raises(price, S, K, option_type, q):
    with pytest.raises(ValueError):
        implied_volatility(price, S, K, 1.0, 0.05, option_type=option_type, q=q)


@pytest.mark.parametrize(
    "S, K, T",
    [
        (100.0, 100.0, 0.0),
        (100.0, 100.0, -1.0),
        (0.0, 100.0, 1.0),
        (-100.0, 100.0, 1.0),
        (100.0, 0.0, 1.0),
        (100.0, -100.0, 1.0),
    ],
)
def test_non_positive_inputs_raise(S, K, T):
    with pytest.raises(ValueError):
        implied_volatility(10.0, S, K, T, 0.05)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        implied_volatility(10.0, 100.0, 100.0, 1.0, 0.05, option_type="straddle")


# LOOKS WRONG: the 20-day half-strike call is said to price identically to 16 decimals for sigma 0.05 to 0.60, but I expect a time value near 1e-6 at 0.60 (zero or small positive rate), because d2 is only about 4.9 there.

# NOT SETTLED: "vega at the candidate solution" has no stated cutoff for carrying no volatility information; below what vega (or what other measure) should the result be nan?
