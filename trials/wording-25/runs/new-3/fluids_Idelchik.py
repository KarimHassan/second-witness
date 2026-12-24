import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def test_documented_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.333333
    # Re_l = 0.45/0.4**0.5*1.333333 = 0.948683
    # bracket = 30/0.948683 + 3/0.948683**0.7 + 0.3 = 35.0355
    # dP = 0.765/0.4**4.2 * 35.0355 * 1000*1e-6/8e-4 = 1571.909 Pa
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-10)


def test_unit_modified_reynolds_number():
    # Choose vs so that Re_l = 1:
    # vs = (0.4**0.5/0.45) * mu*(1-0.4)/(rho*dp)
    dp, eps, rho, mu = 0.002, 0.4, 1000.0, 0.001
    vs = (eps**0.5 / 0.45) * mu * (1 - eps) / (rho * dp)
    # bracket = 30/1 + 3/1 + 0.3 = 33.3
    # dP = 0.765/0.4**4.2 * 33.3 * rho*vs**2/dp * 1 m
    expected = 0.765 / 0.4**4.2 * 33.3 * rho * vs**2 / dp
    assert Idelchik(dp=dp, voidage=eps, vs=vs, rho=rho, mu=mu) == pytest.approx(expected, rel=1e-10)


def test_water_at_higher_reynolds_number():
    # Re_Erg = 1000*0.01*0.01/(0.001*0.5) = 200
    # Re_l = 0.45/0.5**0.5*200 = 127.279
    # bracket = 30/127.279 + 3/127.279**0.7 + 0.3 = 0.636579
    # dP = 0.765/0.5**4.2 * 0.636579 * 1000*0.01**2/0.01 * 2 = about 179.0 Pa
    re_l = 0.45 / 0.5**0.5 * 200.0
    expected = 0.765 / 0.5**4.2 * (30 / re_l + 3 / re_l**0.7 + 0.3) * 1000.0 * 0.01**2 / 0.01 * 2.0
    result = Idelchik(dp=0.01, voidage=0.5, vs=0.01, rho=1000.0, mu=0.001, L=2.0)
    assert result == pytest.approx(expected, rel=1e-10)
    assert result == pytest.approx(179.0, rel=1e-3)


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L",
    [
        # air: Re_Erg = 1.2*0.5*0.003/(1.8e-5*0.65) = 153.85
        (0.003, 0.35, 0.5, 1.2, 1.8e-5, 0.5),
        # creeping flow: Re_Erg = 900*1e-5*0.001/(0.1*0.7) = 1.286e-4*1 (below range is avoided next)
        (0.01, 0.3, 1e-3, 900.0, 0.1, 3.0),
        # high voidage: Re_Erg = 1000*0.02*0.005/(0.001*0.2) = 500
        (0.005, 0.8, 0.02, 1000.0, 0.001, 1.5),
    ],
)
def test_matches_documented_equation(dp, voidage, vs, rho, mu, L):
    # Re_Erg = rho*vs*dp/(mu*(1-eps)); Re_l = 0.45/eps**0.5*Re_Erg
    # dP = 0.765/eps**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3) * L*rho*vs**2/dp
    re_erg = rho * vs * dp / (mu * (1 - voidage))
    re_l = 0.45 / np.sqrt(voidage) * re_erg
    expected = 0.765 / voidage**4.2 * (30 / re_l + 3 / re_l**0.7 + 0.3) * L * rho * vs**2 / dp
    assert Idelchik(dp, voidage, vs, rho, mu, L) == pytest.approx(expected, rel=1e-10)


def test_default_length_is_one_metre():
    # L defaults to 1 m, so both calls use the same arithmetic
    args = (0.003, 0.4, 0.05, 1000.0, 0.001)
    assert Idelchik(*args) == pytest.approx(Idelchik(*args, L=1.0), rel=1e-12)


def test_pressure_drop_is_proportional_to_length():
    # dP is proportional to L, so dP(L=2.5) = 2.5*dP(L=1)
    args = (0.003, 0.4, 0.05, 1000.0, 0.001)
    assert Idelchik(*args, L=2.5) == pytest.approx(2.5 * Idelchik(*args, L=1.0), rel=1e-12)

# WORDING: "Cited as by Bernshtein." is an incomplete phrase, and should read like "The equation is attributed to Bernshtein."
# WORDING: "area)[m/s]" is missing a space, and should be "area) [m/s]".
