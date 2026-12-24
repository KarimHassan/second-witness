import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def expected_dp(dp, voidage, vs, rho, mu, L=1.0):
    re_erg = rho * vs * dp / (mu * (1.0 - voidage))
    re_l = 0.45 / np.sqrt(voidage) * re_erg
    bracket = 30.0 / re_l + 3.0 / re_l**0.7 + 0.3
    return 0.765 / voidage**4.2 * bracket * rho * vs**2 / dp * L


def test_documented_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.33333
    # Re_l = 0.45/sqrt(0.4)*1.33333 = 0.948683
    # bracket = 31.6228 + 3.1127 + 0.3 = 35.0355
    # dP = 0.765/0.4^4.2 (35.895) * 35.0355 * (1000*1e-6/8e-4 = 1.25) = 1572.0
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-10)


def test_liquid_case():
    # Re_Erg = 1000*0.0036*0.01/(1e-3*0.36) = 100
    # Re_l = 0.45/0.8*100 = 56.25
    # bracket = 30/56.25 + 3/56.25^0.7 + 0.3 = 0.533333 + 0.178663 + 0.3 = 1.011996
    # dP = 0.765/0.64^4.2 (4.9855) * 1.011996 * (1000*0.0036^2/0.01 = 1.296) = 6.539
    expected = 0.765 / 0.64**4.2 * (30 / 56.25 + 3 / 56.25**0.7 + 0.3) * 1.296
    result = Idelchik(dp=0.01, voidage=0.64, vs=0.0036, rho=1000.0, mu=1e-3)
    assert result == pytest.approx(expected, rel=1e-12)
    assert result == pytest.approx(6.539, rel=1e-3)


def test_gas_case_with_length():
    # Re_Erg = 1.2*0.5*0.003/(1.8e-5*0.64) = 156.25
    # Re_l = 0.45/0.6*156.25 = 117.1875
    # bracket = 0.256 + 0.106884 + 0.3 = 0.662884
    # dP = 0.765/0.36^4.2 (55.872) * 0.662884 * (1.2*0.25/0.003 = 100) * 2 = 7407
    expected = 0.765 / 0.36**4.2 * (30 / 117.1875 + 3 / 117.1875**0.7 + 0.3) * 100 * 2
    result = Idelchik(dp=0.003, voidage=0.36, vs=0.5, rho=1.2, mu=1.8e-5, L=2.0)
    assert result == pytest.approx(expected, rel=1e-12)
    assert result == pytest.approx(7407.0, rel=1e-3)


@pytest.mark.parametrize("voidage", [0.31, 0.4, 0.5, 0.65, 0.79])
@pytest.mark.parametrize("re_erg", [0.002, 0.1, 1.0, 20.0, 900.0])
def test_equation_over_valid_range(voidage, re_erg):
    # vs is chosen from vs = Re_Erg*mu*(1 - eps)/(rho*dp)
    dp, rho, mu, L = 0.002, 900.0, 5e-3, 0.7
    vs = re_erg * mu * (1.0 - voidage) / (rho * dp)
    result = Idelchik(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)
    assert result == pytest.approx(expected_dp(dp, voidage, vs, rho, mu, L), rel=1e-12)


def test_default_length_is_one_metre():
    args = dict(dp=0.005, voidage=0.45, vs=0.02, rho=1000.0, mu=1e-3)
    assert Idelchik(**args) == pytest.approx(Idelchik(L=1.0, **args), rel=1e-14)


def test_pressure_drop_is_proportional_to_length():
    # dP/L is independent of L, so L = 3.5 gives 3.5 times the L = 1 value
    args = dict(dp=0.005, voidage=0.45, vs=0.02, rho=1000.0, mu=1e-3)
    assert Idelchik(L=3.5, **args) == pytest.approx(3.5 * Idelchik(**args), rel=1e-12)

# WORDING: "Cited as by Bernshtein." is garbled, and should read "Also cited as being due to Bernshtein."
