import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def test_documented_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.33333
    # Re_l = 0.45/0.4**0.5*1.33333 = 0.948683
    # bracket = 31.6228 + 3.11269 + 0.3 = 35.0354
    # dP = (1000*1e-6/8e-4) * 0.765/0.4**4.2 * 35.0354 = 1.25*35.893*35.0354 = 1571.91
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-9)


def test_water_high_reynolds_with_length():
    # Re_Erg = 1000*0.02*0.01/(1e-3*0.5) = 400
    # Re_l = 0.45/0.5**0.5*400 = 254.558
    # prefactor = L*rho*vs^2/dp = 2*1000*4e-4/0.01 = 80
    # dP = 80 * 0.765/0.5**4.2 * (30/254.558 + 3/254.558**0.7 + 0.3) ~ 539.9
    re_l = 0.45 / np.sqrt(0.5) * 400.0
    expected = 80.0 * 0.765 / 0.5**4.2 * (30.0 / re_l + 3.0 / re_l**0.7 + 0.3)
    result = Idelchik(dp=0.01, voidage=0.5, vs=0.02, rho=1000.0, mu=1e-3, L=2.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_gas_flow_low_voidage():
    # Re_Erg = 1.2*0.5*0.003/(1.8e-5*0.65) = 153.846
    # Re_l = 0.45/0.35**0.5*153.846 = 117.02
    # prefactor = 0.5*1.2*0.25/0.003 = 50
    # dP = 50 * 0.765/0.35**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3)
    re_l = 0.45 / np.sqrt(0.35) * (0.0018 / (1.8e-5 * 0.65))
    expected = 50.0 * 0.765 / 0.35**4.2 * (30.0 / re_l + 3.0 / re_l**0.7 + 0.3)
    result = Idelchik(dp=0.003, voidage=0.35, vs=0.5, rho=1.2, mu=1.8e-5, L=0.5)
    assert result == pytest.approx(expected, rel=1e-9)


def test_high_voidage():
    # Re_Erg = 800*0.01*0.002/(0.005*0.2) = 16
    # Re_l = 0.45/0.8**0.5*16 = 8.0498
    # prefactor = 1*800*1e-4/0.002 = 40
    # dP = 40 * 0.765/0.8**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3)
    re_l = 0.45 / np.sqrt(0.8) * 16.0
    expected = 40.0 * 0.765 / 0.8**4.2 * (30.0 / re_l + 3.0 / re_l**0.7 + 0.3)
    result = Idelchik(dp=0.002, voidage=0.8, vs=0.01, rho=800.0, mu=0.005)
    assert result == pytest.approx(expected, rel=1e-9)


def test_creeping_flow():
    # Re_Erg = 1000*1e-5*1e-4/(0.1*0.6) = 1.66667e-5/1 -> use vs=1e-2, mu=1:
    # Re_Erg = 1000*1e-2*1e-4/(1*0.6) = 1/600
    # Re_l = 0.45/0.4**0.5/600 = 0.00118585
    # prefactor = 1000*1e-4/1e-4 = 1000
    # dP = 1000 * 0.765/0.4**4.2 * (30/Re_l + 3/Re_l**0.7 + 0.3)
    re_l = 0.45 / np.sqrt(0.4) / 600.0
    expected = 1000.0 * 0.765 / 0.4**4.2 * (30.0 / re_l + 3.0 / re_l**0.7 + 0.3)
    result = Idelchik(dp=1e-4, voidage=0.4, vs=1e-2, rho=1000.0, mu=1.0)
    assert result == pytest.approx(expected, rel=1e-9)


def test_default_length_is_one_metre():
    # L = 1 m is the documented default
    args = dict(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert Idelchik(**args) == pytest.approx(Idelchik(L=1.0, **args), rel=1e-12)


def test_linear_in_length():
    # dP is proportional to L: 3.5 * 1571.909125999067 = 5501.68194
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3, L=3.5)
    assert result == pytest.approx(3.5 * 1571.909125999067, rel=1e-9)


def test_dynamic_similarity():
    # Doubling dp and halving vs keeps Re fixed; rho*vs^2/dp scales by 1/4 * 1/2 = 1/8
    base = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    scaled = Idelchik(dp=1.6e-3, voidage=0.4, vs=5e-4, rho=1e3, mu=1e-3)
    assert scaled == pytest.approx(base / 8.0, rel=1e-9)


def test_increases_with_velocity():
    # every term, rho*vs^2/dp times Re^-1, Re^-0.7 or Re^0, rises with vs
    results = [Idelchik(dp=0.002, voidage=0.4, vs=v, rho=1000.0, mu=1e-3)
               for v in (1e-4, 1e-3, 1e-2, 1e-1)]
    assert np.all(np.diff(results) > 0)


# WORDING: "Cited as by Bernshtein." is an incomplete sentence, and should read "It is cited as being by Bernshtein."
