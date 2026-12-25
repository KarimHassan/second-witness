import math

import numpy as np
import pytest

from src.quantlib.options import implied_volatility


def _cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _bs(S, K, T, r, sigma, option_type="call", q=0.0):
    # Black-Scholes-Merton with continuous dividend yield q
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * math.exp(-q * T) * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * math.exp(-q * T) * _cdf(-d1)


def test_textbook_atm_call():
    # S=K=100, T=1, r=0.05, sigma=0.2: d1=0.35, d2=0.15
    # C = 100*N(0.35) - 100*exp(-0.05)*N(0.15) = 10.450583572185565
    result = implied_volatility(10.450583572185565, 100, 100, 1.0, 0.05)
    assert result == pytest.approx(0.2, abs=1e-6)


def test_textbook_atm_put():
    # P = C - S + K*exp(-rT) = 10.450583572 - 100 + 95.122942450 = 5.573526022
    result = implied_volatility(5.573526022256971, 100, 100, 1.0, 0.05, "put")
    assert result == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize(
    "S,K,T,r,q,sigma",
    [
        (100, 110, 0.5, 0.03, 0.0, 0.25),
        (100, 90, 2.0, 0.01, 0.04, 0.35),
        (50, 50, 0.25, -0.01, 0.02, 0.6),
        (100, 150, 0.5, 0.02, 0.0, 0.3),
        (100, 100, 1.0, 0.05, 0.03, 1.5),
        (4000, 4200, 0.75, 0.04, 0.015, 0.18),
    ],
)
def test_round_trip(option_type, S, K, T, r, q, sigma):
    # expected value is the sigma used to build the Black-Scholes price
    price = _bs(S, K, T, r, sigma, option_type, q)
    result = implied_volatility(price, S, K, T, r, option_type, q)
    assert result == pytest.approx(sigma, abs=1e-4)
    # convergence is on price, within tol=1e-6
    assert _bs(S, K, T, r, result, option_type, q) == pytest.approx(price, abs=2e-6)


@pytest.mark.parametrize("max_iter", [0, 1])
def test_bisection_fallback_finds_same_root(max_iter):
    # sigma=0.45 builds the price; limiting Newton must hand over to bisection
    price = _bs(100, 130, 1.0, 0.05, 0.45)
    result = implied_volatility(price, 100, 130, 1.0, 0.05, max_iter=max_iter)
    assert result == pytest.approx(0.45, abs=1e-4)


def test_tighter_tolerance():
    # expected sigma=0.22, price error at most 1e-10
    price = _bs(100, 105, 1.0, 0.02, 0.22)
    result = implied_volatility(price, 100, 105, 1.0, 0.02, tol=1e-10)
    assert result == pytest.approx(0.22, abs=1e-8)


@pytest.mark.parametrize("option_type", ["CALL", "Call", "PUT", "Put"])
def test_option_type_case_insensitive(option_type):
    # price built with sigma=0.3
    price = _bs(100, 100, 1.0, 0.05, 0.3, option_type.lower())
    result = implied_volatility(price, 100, 100, 1.0, 0.05, option_type)
    assert result == pytest.approx(0.3, abs=1e-5)


@pytest.mark.parametrize("option_type,S,K", [("call", 100, 50), ("put", 50, 100)])
def test_uninformative_quote_returns_nan(option_type, S, K):
    # r=q=0, so intrinsic = |100-50| = 50; a price equal to it has no time value
    result = implied_volatility(50.0, S, K, 20 / 365, 0.0, option_type)
    assert np.isnan(result)


def test_invalid_option_type():
    with pytest.raises(ValueError):
        implied_volatility(10.0, 100, 100, 1.0, 0.05, "straddle")


@pytest.mark.parametrize(
    "S,K,T",
    [(100, 100, 0.0), (100, 100, -1.0), (0.0, 100, 1.0),
     (-100, 100, 1.0), (100, 0.0, 1.0), (100, -100, 1.0)],
)
def test_non_positive_inputs(S, K, T):
    with pytest.raises(ValueError):
        implied_volatility(10.0, S, K, T, 0.05)


@pytest.mark.parametrize(
    "price,S,K,r,option_type,q",
    [
        # call floor: 100 - 80*exp(-0.05) = 23.90
        (23.0, 100, 80, 0.05, "call", 0.0),
        # put floor: 120*exp(-0.05) - 100 = 14.15
        (13.0, 100, 120, 0.05, "put", 0.0),
        # call floor with yield: 100*exp(-0.10) - 50 = 40.48
        (40.0, 100, 50, 0.0, "call", 0.10),
        # call ceiling: S*exp(-qT) = 100
        (101.0, 100, 100, 0.05, "call", 0.0),
        # call ceiling with yield: 100*exp(-0.10) = 90.48
        (95.0, 100, 100, 0.05, "call", 0.10),
        # put ceiling: K*exp(-rT) = 100*exp(-0.05) = 95.12
        (96.0, 100, 100, 0.05, "put", 0.0),
        # a price cannot be negative
        (-1.0, 100, 100, 0.05, "call", 0.0),
    ],
)
def test_arbitrage_violations(price, S, K, r, option_type, q):
    with pytest.raises(ValueError):
        implied_volatility(price, S, K, 1.0, r, option_type, q)


# LOOKS WRONG: a 20-day half-spot-strike call is said to price identically to 16 decimals for sigma 0.05 to 0.60, but at r=q=0, T=20/365 and S=100 its time value at 0.60 is about 7e-7 (against essentially 0 at 0.05), so the prices differ, though by less than the default tol.
# NOT SETTLED: how small must vega be for a quote to count as carrying no volatility information, and does that threshold depend on tol or the scale of S?
# NOT SETTLED: what are the values of MIN_SIGMA and MAX_SIGMA, which decide whether a very low or very high implied volatility is returned or gives nan?
