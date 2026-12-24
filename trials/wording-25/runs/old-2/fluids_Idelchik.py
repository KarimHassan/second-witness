import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def expected_dp(dp, voidage, vs, rho, mu, L=1.0):
    re_erg = rho * vs * dp / (mu * (1.0 - voidage))
    re_l = 0.45 / np.sqrt(voidage) * re_erg
    bracket = 30.0 / re_l + 3.0 / re_l**0.7 + 0.3
    return 0.765 / voidage**4.2 * bracket * L * rho * vs**2 / dp


def test_documented_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.33333
    # Re_l = 0.45/sqrt(0.4)*1.33333 = 0.948683
    # bracket = 31.6228 + 3.1127 + 0.3 = 35.0355
    # dP = 0.765/0.4**4.2 * 35.0355 * 1000*1e-6/8e-4 = about 1571.9
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-10)


def test_unit_modified_reynolds_number():
    # voidage = 0.5 and Re_l = 1 require Re_Erg = sqrt(0.5)/0.45
    # Re_Erg = 1000*vs*1e-3/(1e-3*0.5) = 2000*vs, so vs = sqrt(0.5)/0.45/2000
    # bracket = 30 + 3 + 0.3 = 33.3
    # dP = 0.765/0.5**4.2 * 33.3 * 1000*vs**2/1e-3
    vs = np.sqrt(0.5) / 0.45 / 2000.0
    expected = 0.765 / 0.5**4.2 * 33.3 * 1000.0 * vs**2 / 1e-3
    result = Idelchik(dp=1e-3, voidage=0.5, vs=vs, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_low_reynolds_number():
    # Re_Erg = 1000*1e-5*1e-4/(1e-3*0.65) = 0.00153846
    # Re_l = 0.45/sqrt(0.35)*Re_Erg = about 0.00117
    # dP = 0.765/0.35**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3) * 1000*1e-10/1e-4
    re_l = 0.45 / np.sqrt(0.35) * (1e-6 / 6.5e-4)
    expected = 0.765 / 0.35**4.2 * (30 / re_l + 3 / re_l**0.7 + 0.3) * 1e-3
    result = Idelchik(dp=1e-4, voidage=0.35, vs=1e-5, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_high_reynolds_number():
    # Re_Erg = 1.2*0.15*0.02/(1.8e-5*0.25) = 800
    # Re_l = 0.45/sqrt(0.75)*800 = about 415.69
    # rho*vs**2/dp = 1.2*0.0225/0.02 = 1.35
    # dP = 0.765/0.75**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3) * 1.35
    re_l = 0.45 / np.sqrt(0.75) * 800.0
    expected = 0.765 / 0.75**4.2 * (30 / re_l + 3 / re_l**0.7 + 0.3) * 1.35
    result = Idelchik(dp=0.02, voidage=0.75, vs=0.15, rho=1.2, mu=1.8e-5)
    assert result == pytest.approx(expected, rel=1e-10)


def test_explicit_length():
    # Re_Erg = 1.2*0.1*0.01/(1.8e-5*0.6) = 111.111
    # Re_l = 0.45/sqrt(0.4)*111.111 = about 79.057
    # L*rho*vs**2/dp = 2.5*1.2*0.01/0.01 = 3.0
    # dP = 0.765/0.4**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3) * 3.0
    re_l = 0.45 / np.sqrt(0.4) * (0.0012 / 1.08e-5)
    expected = 0.765 / 0.4**4.2 * (30 / re_l + 3 / re_l**0.7 + 0.3) * 3.0
    result = Idelchik(dp=0.01, voidage=0.4, vs=0.1, rho=1.2, mu=1.8e-5, L=2.5)
    assert result == pytest.approx(expected, rel=1e-10)


def test_default_length_is_one_metre():
    # L omitted must equal L = 1.0 m
    args = dict(dp=0.005, voidage=0.45, vs=0.05, rho=998.0, mu=1e-3)
    assert Idelchik(**args) == pytest.approx(Idelchik(L=1.0, **args), rel=1e-12)


def test_pressure_drop_proportional_to_length():
    # dP is proportional to L, so dP(L=3.7) = 3.7*dP(L=1)
    args = dict(dp=0.005, voidage=0.45, vs=0.05, rho=998.0, mu=1e-3)
    assert Idelchik(L=3.7, **args) == pytest.approx(3.7 * Idelchik(**args), rel=1e-12)


@pytest.mark.parametrize("voidage", [0.31, 0.4, 0.55, 0.7, 0.79])
@pytest.mark.parametrize("vs", [1e-4, 1e-2, 0.2])
def test_matches_documented_equation_over_range(voidage, vs):
    # expected = 0.765/eps**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3) * L*rho*vs**2/dp
    # with Re_l = 0.45/sqrt(eps) * rho*vs*dp/(mu*(1 - eps))
    # Re_Erg = 1000*vs*2e-3/(1e-3*(1 - eps)) lies between 0.28 and 1905;
    # cases above the documented limit of 1000 are avoided by using dp = 1e-3
    result = Idelchik(dp=1e-3, voidage=voidage, vs=vs, rho=1000.0, mu=1e-3, L=0.8)
    expected = expected_dp(1e-3, voidage, vs, 1000.0, 1e-3, L=0.8)
    assert result == pytest.approx(expected, rel=1e-10)
