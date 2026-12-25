import numpy as np
import pytest

from src.quantlib.options import bs_price

TOL = 1e-5


def test_documented_example():
    assert round(bs_price(100, 100, 1.0, 0.05, 0.2, "call"), 2) == 10.45


def test_atm_call_value():
    # d1 = (ln(1) + 0.05 + 0.02) / 0.2 = 0.35, d2 = 0.15
    # 100*N(0.35) - 100*exp(-0.05)*N(0.15)
    # = 63.683065 - 95.122942*0.559618 = 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "call") == pytest.approx(10.450584, abs=TOL)


def test_atm_put_value():
    # parity: 10.450584 - 100 + 95.122942 = 5.573526
    assert bs_price(100, 100, 1.0, 0.05, 0.2, "put") == pytest.approx(5.573526, abs=TOL)


def test_non_unit_expiry_call():
    # S=42, K=40, T=0.5, r=0.1, sigma=0.2
    # d1 = 0.769263, d2 = 0.627841
    # 42*N(d1) - 40*exp(-0.05)*N(d2) = 4.759422
    assert bs_price(42, 40, 0.5, 0.1, 0.2, "call") == pytest.approx(4.759422, abs=TOL)


def test_non_unit_expiry_put():
    # 40*exp(-0.05)*N(-0.627841) - 42*N(-0.769263) = 0.808599
    assert bs_price(42, 40, 0.5, 0.1, 0.2, "put") == pytest.approx(0.808599, abs=TOL)


def test_dividend_yield_call():
    # d1 = (0.05 - 0.02 + 0.02) / 0.2 = 0.25, d2 = 0.05
    # 100*exp(-0.02)*N(0.25) - 100*exp(-0.05)*N(0.05)
    # = 58.685115 - 49.458109 = 9.227006
    got = bs_price(100, 100, 1.0, 0.05, 0.2, "call", q=0.02)
    assert got == pytest.approx(9.227006, abs=TOL)


def test_dividend_yield_put():
    # parity: 9.227006 - 98.019867 + 95.122942 = 6.330081
    got = bs_price(100, 100, 1.0, 0.05, 0.2, "put", q=0.02)
    assert got == pytest.approx(6.330081, abs=TOL)


def test_default_option_type_is_call_and_default_q_is_zero():
    # same inputs as the ATM call: 10.450584
    assert bs_price(100, 100, 1.0, 0.05, 0.2) == pytest.approx(10.450584, abs=TOL)


@pytest.mark.parametrize("name, expected", [
    ("CALL", 10.450584),  # ATM call
    ("Call", 10.450584),  # ATM call
    ("PUT", 5.573526),    # ATM put
    ("Put", 5.573526),    # ATM put
])
def test_option_type_case_insensitive(name, expected):
    assert bs_price(100, 100, 1.0, 0.05, 0.2, name) == pytest.approx(expected, abs=TOL)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        bs_price(100, 100, 1.0, 0.05, 0.2, "straddle")


@pytest.mark.parametrize("T", [0.0, -0.5])
@pytest.mark.parametrize("S, option_type, expected", [
    (120, "call", 20.0),  # max(120 - 100, 0)
    (80, "call", 0.0),    # max(80 - 100, 0)
    (80, "put", 20.0),    # max(100 - 80, 0)
    (120, "put", 0.0),    # max(100 - 120, 0)
])
def test_expired_returns_intrinsic(T, S, option_type, expected):
    got = bs_price(S, 100, T, 0.05, 0.2, option_type, q=0.02)
    assert got == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("sigma", [0.0, -0.2])
@pytest.mark.parametrize("S, option_type, expected", [
    # 120*exp(-0.04) - 100*exp(-0.1) = 115.294733 - 90.483742 = 24.810991
    (120, "call", 24.810991),
    # max(76.863155 - 90.483742, 0) = 0
    (80, "call", 0.0),
    # 100*exp(-0.1) - 80*exp(-0.04) = 90.483742 - 76.863155 = 13.620587
    (80, "put", 13.620587),
    # max(90.483742 - 115.294733, 0) = 0
    (120, "put", 0.0),
])
def test_non_positive_vol_returns_discounted_forward_intrinsic(sigma, S, option_type, expected):
    got = bs_price(S, 100, 2.0, 0.05, sigma, option_type, q=0.02)
    assert got == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("S, K, T, r, sigma, q", [
    (100, 90, 0.25, 0.03, 0.4, 0.01),
    (50, 70, 3.0, -0.01, 0.15, 0.04),
    (200, 150, 1.5, 0.08, 0.6, 0.0),
])
def test_put_call_parity(S, K, T, r, sigma, q):
    call = bs_price(S, K, T, r, sigma, "call", q=q)
    put = bs_price(S, K, T, r, sigma, "put", q=q)
    # C - P = S*exp(-qT) - K*exp(-rT)
    expected = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert call - put == pytest.approx(expected, abs=1e-8)
