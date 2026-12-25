import math

import numpy as np
import pytest

from src.quantlib.options import implied_volatility


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sigma, kind="call", q=0.0):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return S * math.exp(-q * T) * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * math.exp(-q * T) * _cdf(-d1)


def test_textbook_atm_call():
    # d1 = (0.05 + 0.02)/0.2 = 0.35, d2 = 0.15
    # C = 100*N(0.35) - 100*exp(-0.05)*N(0.15) = 10.450583572
    iv = implied_volatility(10.450583572, 100.0, 100.0, 1.0, 0.05)
    assert iv == pytest.approx(0.2, abs=1e-6)


def test_textbook_atm_put():
    # P = C - S + K*exp(-rT) = 10.450583572 - 100 + 95.122942450 = 5.573526022
    iv = implied_volatility(5.573526022, 100.0, 100.0, 1.0, 0.05, option_type="put")
    assert iv == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.08, 0.25, 0.8, 1.5])
@pytest.mark.parametrize("K", [80.0, 100.0, 125.0])
def test_round_trip_with_dividend_yield(kind, sigma, K):
    # price = Black-Scholes(S=100, K, T=1, r=0.05, q=0.02, sigma); expected = sigma
    price = _bs(100.0, K, 1.0, 0.05, sigma, kind, q=0.02)
    iv = implied_volatility(price, 100.0, K, 1.0, 0.05, option_type=kind, q=0.02)
    # A price error of 1e-6 is a small sigma error wherever vega exceeds 0.1
    assert iv == pytest.approx(sigma, abs=1e-4)


def test_short_expiry_atm_round_trip():
    # T = 0.02, sigma = 0.3; vega is about 100*0.3989*sqrt(0.02) = 5.6, so identified
    price = _bs(100.0, 100.0, 0.02, 0.01, 0.3)
    iv = implied_volatility(price, 100.0, 100.0, 0.02, 0.01)
    assert iv == pytest.approx(0.3, abs=1e-5)


def test_negative_rate_round_trip():
    # sigma = 0.2 is used to generate the price, so it is the expected result
    price = _bs(100.0, 105.0, 0.5, -0.01, 0.2)
    iv = implied_volatility(price, 100.0, 105.0, 0.5, -0.01)
    assert iv == pytest.approx(0.2, abs=1e-5)


def test_bisection_fallback_after_newton_budget():
    # One Newton step is allowed, then bisection; expected is the generating sigma 0.7
    price = _bs(100.0, 140.0, 1.0, 0.03, 0.7)
    iv = implied_volatility(price, 100.0, 140.0, 1.0, 0.03, max_iter=1)
    assert iv == pytest.approx(0.7, abs=1e-5)


@pytest.mark.parametrize("kind", ["CALL", "Call", "PUT", "Put"])
def test_option_type_is_case_insensitive(kind):
    # price generated at sigma = 0.2 for the matching lower-case type
    price = _bs(100.0, 100.0, 1.0, 0.05, 0.2, kind.lower())
    iv = implied_volatility(price, 100.0, 100.0, 1.0, 0.05, option_type=kind)
    assert iv == pytest.approx(0.2, abs=1e-6)


def test_unidentified_volatility_returns_nan():
    # r = 0: discounted intrinsic = 100 - 50 = 50; the 20-day time value is
    # negligible against tol for a wide range of sigma, so the expected result is nan
    iv = implied_volatility(50.0, 100.0, 50.0, 20.0 / 365.0, 0.0)
    assert np.isnan(iv)


@pytest.mark.parametrize(
    "price,S,K,T,r,kind,q",
    [
        # call intrinsic = 100 - 80*exp(-0.05) = 23.90; 23.0 is below it
        (23.0, 100.0, 80.0, 1.0, 0.05, "call", 0.0),
        # put intrinsic = 120*exp(-0.05) - 100 = 14.15; 13.0 is below it
        (13.0, 100.0, 120.0, 1.0, 0.05, "put", 0.0),
        # call upper bound = 100*exp(-0.10) = 90.48; 95.0 is above it
        (95.0, 100.0, 100.0, 1.0, 0.05, "call", 0.10),
        # put upper bound = 100*exp(-0.05) = 95.12; 97.0 is above it
        (97.0, 100.0, 100.0, 1.0, 0.05, "put", 0.0),
        # an option price cannot be negative
        (-1.0, 100.0, 100.0, 1.0, 0.05, "call", 0.0),
    ],
)
def test_no_arbitrage_violation_raises(price, S, K, T, r, kind, q):
    with pytest.raises(ValueError):
        implied_volatility(price, S, K, T, r, option_type=kind, q=q)


@pytest.mark.parametrize(
    "S,K,T,kind",
    [
        (100.0, 100.0, 1.0, "straddle"),
        (100.0, 100.0, 0.0, "call"),
        (100.0, 100.0, -1.0, "call"),
        (0.0, 100.0, 1.0, "call"),
        (-100.0, 100.0, 1.0, "call"),
        (100.0, 0.0, 1.0, "call"),
        (100.0, -100.0, 1.0, "call"),
    ],
)
def test_invalid_inputs_raise(S, K, T, kind):
    with pytest.raises(ValueError):
        implied_volatility(10.0, S, K, T, 0.05, option_type=kind)


# LOOKS WRONG: the 20-day half-spot call is said to price identically to 16 decimals for sigma 0.05 to 0.60, but at sigma 0.60 (T=20/365, r=0) its time value is of order 1e-6, so the prices should differ around the sixth or seventh decimal.

# NOT SETTLED: how flat is too flat: what vega threshold (absolute, or relative to tol or price) makes a quote unidentified and returns nan?
