import math

import numpy as np
import pytest

from src.quantlib.options import implied_volatility


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sigma, option_type="call", q=0.0):
    # d1 = [ln(S/K) + (r - q + sigma^2/2)T] / (sigma sqrt(T)); d2 = d1 - sigma sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * math.exp(-q * T) * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * math.exp(-q * T) * _cdf(-d1)


@pytest.mark.parametrize(
    "price, option_type",
    [
        # d1 = (0 + 0.05 + 0.02)/0.2 = 0.35, d2 = 0.15
        # call = 100 N(0.35) - 100 e^-0.05 N(0.15) = 10.450583572
        (10.450583572185565, "call"),
        # put = call - 100 + 100 e^-0.05 = 10.450583572 - 4.877057550 = 5.573526022
        (5.573526022256971, "put"),
    ],
)
def test_textbook_at_the_money(price, option_type):
    result = implied_volatility(price, 100.0, 100.0, 1.0, 0.05, option_type)
    assert result == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize(
    "price, option_type",
    [
        # d1 = [ln(42/40) + (0.1 + 0.02)0.5]/(0.2 sqrt(0.5)) = 0.7693, d2 = 0.6278
        # call = 42 N(d1) - 40 e^-0.05 N(d2) = 4.759422
        (4.759422, "call"),
        # put = 40 e^-0.05 N(-d2) - 42 N(-d1) = 0.808599
        (0.808599, "put"),
    ],
)
def test_textbook_six_month_option(price, option_type):
    result = implied_volatility(price, 42.0, 40.0, 0.5, 0.10, option_type)
    assert result == pytest.approx(0.2, abs=1e-5)


def test_at_the_money_zero_rate():
    # price = 100 (2 N(0.1) - 1) = 100 (2*0.539827837277 - 1) = 7.965567455
    result = implied_volatility(7.965567455405804, 100.0, 100.0, 1.0, 0.0)
    assert result == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [90.0, 100.0, 110.0])
@pytest.mark.parametrize("T", [0.25, 1.0, 2.0])
@pytest.mark.parametrize("sigma", [0.2, 0.4, 0.8])
def test_round_trip(option_type, K, T, sigma):
    # expected sigma is the one used to generate the Black-Scholes price
    price = _bs(100.0, K, T, 0.03, sigma, option_type)
    result = implied_volatility(price, 100.0, K, T, 0.03, option_type)
    assert result == pytest.approx(sigma, abs=1e-5)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_dividend_yield(option_type):
    # price generated at sigma = 0.3 with q = 0.04
    price = _bs(100.0, 105.0, 0.75, 0.05, 0.3, option_type, q=0.04)
    result = implied_volatility(price, 100.0, 105.0, 0.75, 0.05, option_type, q=0.04)
    assert result == pytest.approx(0.3, abs=1e-5)


def test_default_is_call_without_dividends():
    # same quote as the textbook call, sigma = 0.2
    result = implied_volatility(10.450583572185565, 100.0, 100.0, 1.0, 0.05)
    assert result == pytest.approx(0.2, abs=1e-6)


@pytest.mark.parametrize("option_type", ["CALL", "Call", "PUT", "Put"])
def test_option_type_case_insensitive(option_type):
    # price generated at sigma = 0.25
    price = _bs(100.0, 100.0, 1.0, 0.05, 0.25, option_type.lower())
    result = implied_volatility(price, 100.0, 100.0, 1.0, 0.05, option_type)
    assert result == pytest.approx(0.25, abs=1e-5)


def test_bisection_fallback_without_newton_iterations():
    # max_iter = 0 leaves no Newton steps, so bisection must find sigma = 0.2
    result = implied_volatility(10.450583572185565, 100.0, 100.0, 1.0, 0.05, max_iter=0)
    assert result == pytest.approx(0.2, abs=1e-5)


def test_tighter_tolerance_reprices_quote():
    # |BS(result) - price| must be within tol = 1e-9 (plus rounding)
    price = _bs(100.0, 120.0, 0.5, 0.02, 0.35)
    result = implied_volatility(price, 100.0, 120.0, 0.5, 0.02, tol=1e-9)
    assert np.isfinite(result)
    assert _bs(100.0, 120.0, 0.5, 0.02, result) == pytest.approx(price, abs=2e-9)


@pytest.mark.parametrize(
    "price, S, K, option_type",
    [
        # deep ITM call at intrinsic: 100 - 50 = 50
        (50.0, 100.0, 50.0, "call"),
        # deep ITM put at intrinsic: 100 - 50 = 50
        (50.0, 50.0, 100.0, "put"),
        # deep OTM call, price far below tol: no volatility information
        (1e-12, 100.0, 200.0, "call"),
    ],
)
def test_unidentified_volatility_is_nan(price, S, K, option_type):
    result = implied_volatility(price, S, K, 20.0 / 365.0, 0.0, option_type)
    assert math.isnan(result)


@pytest.mark.parametrize(
    "price, S, K, r, option_type, q",
    [
        # call intrinsic = 100 - 80 e^-0.05 = 23.90; 23.0 is below
        (23.0, 100.0, 80.0, 0.05, "call", 0.0),
        # put intrinsic = 120 e^-0.05 - 100 = 14.15; 13.0 is below
        (13.0, 100.0, 120.0, 0.05, "put", 0.0),
        # call upper bound = S e^-qT = 100 e^-0.1 = 90.48; 95 is above
        (95.0, 100.0, 100.0, 0.05, "call", 0.1),
        # put upper bound = K e^-rT = 100 e^-0.05 = 95.12; 97 is above
        (97.0, 100.0, 100.0, 0.05, "put", 0.0),
        # negative price is below any intrinsic value
        (-1.0, 100.0, 100.0, 0.05, "call", 0.0),
    ],
)
def test_arbitrage_violation_raises(price, S, K, r, option_type, q):
    with pytest.raises(ValueError):
        implied_volatility(price, S, K, 1.0, r, option_type, q=q)


@pytest.mark.parametrize(
    "S, K, T, option_type",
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
def test_invalid_inputs_raise(S, K, T, option_type):
    with pytest.raises(ValueError):
        implied_volatility(10.0, S, K, T, 0.05, option_type)


# LOOKS WRONG: a 20-day call struck at half spot "prices identically to 16 decimal places" for sigma 0.05 to 0.60, but I expect about 8e-7 of time value at sigma 0.60 (S=100, K=50, r=0), so the prices agree only to within about the default tol.

# NOT SETTLED: MIN_SIGMA and MAX_SIGMA are not given, so what are they, and should a quote implying a very high or very low volatility return a number or nan?
# NOT SETTLED: the vega level below which a quote "carries no volatility information" is not given, so what threshold, in what units, decides between a number and nan?
