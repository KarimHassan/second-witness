import numpy as np
import pytest

from src.quantlib.options import bs_price


def test_documented_example():
    # d1 = (ln(1) + 0.05 + 0.02) / 0.2 = 0.35, d2 = 0.15
    # 100*N(0.35) - 100*exp(-0.05)*N(0.15) = 10.450584, rounded 10.45
    assert round(bs_price(100, 100, 1.0, 0.05, 0.2, "call"), 2) == 10.45


def test_put_at_the_money():
    # call - S + K*exp(-rT) = 10.450584 - 100 + 95.122942 = 5.573526
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "put") == pytest.approx(5.573526, abs=1e-5)


@pytest.mark.parametrize(
    "option_type, expected",
    [
        # d1 = (ln(42/40) + (0.1 + 0.02)*0.5) / (0.2*sqrt(0.5)) = 0.769263
        # d2 = d1 - 0.141421 = 0.627841
        # call = 42*N(d1) - 40*exp(-0.05)*N(d2) = 4.759422
        ("call", 4.759422),
        # put = 40*exp(-0.05)*N(-d2) - 42*N(-d1) = 0.808599
        ("put", 0.808599),
    ],
)
def test_in_the_money_call_and_out_of_the_money_put(option_type, expected):
    price = bs_price(42, 40, 0.5, 0.1, 0.2, option_type)
    assert price == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize(
    "option_type, expected",
    [
        # d1 = (0 + (0.05 - 0.02 + 0.02)*1) / 0.2 = 0.25, d2 = 0.05
        # call = 98.019867*N(0.25) - 95.122942*N(0.05)
        #      = 58.685115 - 49.458109 = 9.227006
        ("call", 9.227006),
        # put = 9.227006 - 98.019867 + 95.122942 = 6.330081
        ("put", 6.330081),
    ],
)
def test_dividend_yield(option_type, expected):
    price = bs_price(100, 100, 1.0, 0.05, 0.2, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-5)


def test_defaults_are_call_and_zero_dividend():
    # Same inputs as the documented example: 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2) == pytest.approx(10.450584, abs=1e-5)


@pytest.mark.parametrize("S, K, T, r, sigma, q", [
    (100, 80, 0.25, 0.03, 0.4, 0.0),
    (50, 70, 2.0, 0.01, 0.15, 0.04),
    (120, 100, 5.0, -0.01, 0.3, 0.02),
])
def test_put_call_parity(S, K, T, r, sigma, q):
    call = bs_price(S, K, T, r, sigma, "call", q)
    put = bs_price(S, K, T, r, sigma, "put", q)
    # C - P = S*exp(-qT) - K*exp(-rT)
    expected = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert call - put == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("option_type, canonical", [
    ("CALL", "call"),
    ("Call", "call"),
    ("PUT", "put"),
    ("pUt", "put"),
])
def test_option_type_is_case_insensitive(option_type, canonical):
    actual = bs_price(100, 90, 1.0, 0.05, 0.2, option_type)
    expected = bs_price(100, 90, 1.0, 0.05, 0.2, canonical)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("T", [0.0, -0.5])
@pytest.mark.parametrize("S, option_type, expected", [
    (110, "call", 10.0),  # max(110 - 100, 0) = 10
    (90, "call", 0.0),    # max(90 - 100, 0) = 0
    (90, "put", 10.0),    # max(100 - 90, 0) = 10
    (110, "put", 0.0),    # max(100 - 110, 0) = 0
])
def test_expired_returns_immediate_intrinsic(T, S, option_type, expected):
    price = bs_price(S, 100, T, 0.05, 0.2, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("sigma", [0.0, -0.2])
@pytest.mark.parametrize("K, option_type, expected", [
    # 100*exp(-0.02) - 90*exp(-0.05) = 98.019867 - 85.610648 = 12.409219
    (90, "call", 12.409219),
    # max(85.610648 - 98.019867, 0) = 0
    (90, "put", 0.0),
    # max(98.019867 - 104.635237, 0) = 0
    (110, "call", 0.0),
    # 110*exp(-0.05) - 100*exp(-0.02) = 104.635237 - 98.019867 = 6.615369
    (110, "put", 6.615369),
])
def test_non_positive_volatility(sigma, K, option_type, expected):
    price = bs_price(100, K, 1.0, 0.05, sigma, option_type, q=0.02)
    assert price == pytest.approx(expected, abs=1e-5)


def test_zero_volatility_uses_discounted_strike():
    # Spot is below strike, but 100 - 101*exp(-0.05)
    # = 100 - 96.074172 = 3.925828
    price = bs_price(100, 101, 1.0, 0.05, 0.0, "call")
    assert price == pytest.approx(3.925828, abs=1e-5)


@pytest.mark.parametrize("option_type", ["straddle", "c", ""])
def test_invalid_option_type_raises(option_type):
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, option_type)
