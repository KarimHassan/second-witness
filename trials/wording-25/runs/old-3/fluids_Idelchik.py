import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def test_docstring_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.333333
    # Re_l = 0.45/0.4**0.5*1.333333 = 0.948683
    # bracket = 31.62278 + 3.11269 + 0.3 = 35.03547
    # dP = (1000*1e-6/8e-4=1.25) * (0.765/0.4**4.2=35.8930) * 35.03547 = 1571.909
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-10)


@pytest.mark.parametrize("Re_l", [0.01, 1.0, 10.0, 100.0])
def test_voidage_036_at_chosen_Re_l(Re_l):
    # eps = 0.36, so eps**0.5 = 0.6 and Re_l = 0.75*Re_Erg
    # Re_Erg = Re_l/0.75
    # vs = Re_Erg*mu*(1 - 0.36)/(rho*dp)
    dp, rho, mu = 1e-3, 1000.0, 1e-3
    vs = (Re_l/0.75)*mu*0.64/(rho*dp)
    # dP/L = rho*vs**2/dp * 0.765/0.36**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3)
    expected = rho*vs**2/dp*0.765/0.36**4.2*(30.0/Re_l + 3.0/Re_l**0.7 + 0.3)
    assert Idelchik(dp, 0.36, vs, rho, mu) == pytest.approx(expected, rel=1e-10)


def test_voidage_064_unit_Re_l():
    # eps = 0.64: Re_l = 0.45/0.8*Re_Erg = 0.5625*Re_Erg, so Re_l = 1 at Re_Erg = 16/9
    # vs = 16/9*1e-3*0.36/(1000*1e-3) = 6.4e-4
    # bracket = 30 + 3 + 0.3 = 33.3
    # dP = (1000*6.4e-4**2/1e-3 = 0.4096) * 0.765/0.64**4.2 * 33.3
    expected = 0.4096*0.765/0.64**4.2*33.3
    result = Idelchik(dp=1e-3, voidage=0.64, vs=6.4e-4, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(expected, rel=1e-10)


def test_gas_case():
    # dp = 0.005, eps = 0.5, vs = 0.5, rho = 1.2, mu = 1.8e-5, L = 2
    # Re_Erg = 1.2*0.5*0.005/(1.8e-5*0.5) = 1000/3
    # Re_l = 0.45/0.5**0.5 * 1000/3 = 150*2**0.5 = 212.132
    # dP = 2 * (1.2*0.25/0.005 = 60) * 0.765/0.5**4.2
    #      * (30/212.132 + 3/212.132**0.7 + 0.3)
    Re_l = 150.0*2.0**0.5
    expected = 2.0*60.0*0.765/0.5**4.2*(30.0/Re_l + 3.0/Re_l**0.7 + 0.3)
    result = Idelchik(dp=0.005, voidage=0.5, vs=0.5, rho=1.2, mu=1.8e-5, L=2.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_default_length_is_one_metre():
    args = (8e-4, 0.4, 1e-3, 1e3, 1e-3)
    assert Idelchik(*args) == pytest.approx(Idelchik(*args, L=1.0), rel=1e-12)


@pytest.mark.parametrize("L", [0.25, 2.0, 7.5])
def test_pressure_drop_proportional_to_length(L):
    # dP(L) = L * dP(1 m) = L * 1571.909125999067
    result = Idelchik(8e-4, 0.4, 1e-3, 1e3, 1e-3, L=L)
    assert result == pytest.approx(L*1571.909125999067, rel=1e-10)


def test_dynamic_similarity():
    # Doubling dp and halving vs keeps Re fixed.
    # rho*vs**2/dp then changes by (1/4)/2 = 1/8
    result = Idelchik(dp=1.6e-3, voidage=0.4, vs=5e-4, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067/8.0, rel=1e-10)


@pytest.mark.parametrize("voidage", np.linspace(0.31, 0.79, 7))
def test_matches_documented_equation_across_voidage(voidage):
    dp, vs, rho, mu, L = 2e-3, 0.05, 998.0, 1.1e-3, 1.5
    Re_Erg = rho*vs*dp/(mu*(1.0 - voidage))
    Re_l = 0.45/np.sqrt(voidage)*Re_Erg
    expected = (L*rho*vs**2/dp*0.765/voidage**4.2
                * (30.0/Re_l + 3.0/Re_l**0.7 + 0.3))
    result = Idelchik(dp, voidage, vs, rho, mu, L)
    assert result == pytest.approx(expected, rel=1e-10)
