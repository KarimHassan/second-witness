import numpy as np
import pytest

from fluids.packed_bed import Idelchik


def expected_dp(dp, voidage, vs, rho, mu, L=1.0):
    # Direct transcription of the documented equations
    re_erg = rho * vs * dp / (mu * (1.0 - voidage))
    re_l = 0.45 / np.sqrt(voidage) * re_erg
    bracket = 30.0 / re_l + 3.0 / re_l**0.7 + 0.3
    return 0.765 / voidage**4.2 * bracket * rho * vs**2 * L / dp


def velocity_for_re_l(re_l, dp, voidage, rho, mu):
    # Invert Re_l = (0.45/eps^0.5) * rho*vs*dp/(mu*(1-eps))
    return re_l * np.sqrt(voidage) / 0.45 * mu * (1.0 - voidage) / (rho * dp)


def test_documented_example():
    # Re_Erg = 1000*1e-3*8e-4/(1e-3*0.6) = 1.333333
    # Re_l = 0.45/0.4^0.5*1.333333 = 0.948683
    # bracket = 31.62278 + 3.11269 + 0.3 = 35.03547
    # prefactor = 0.765/0.4^4.2 = 35.893
    # rho*vs^2/dp = 1.25; dP = 35.893*35.03547*1.25 = 1571.9
    result = Idelchik(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert result == pytest.approx(1571.909125999067, rel=1e-10)


@pytest.mark.parametrize(
    "re_l, bracket",
    [
        # 30/0.01 + 3/0.01^0.7 + 0.3
        (0.01, 3000.0 + 3.0 * 10.0**1.4 + 0.3),
        # 30/1 + 3/1 + 0.3 = 33.3
        (1.0, 33.3),
        # 30/10 + 3/10^0.7 + 0.3
        (10.0, 3.0 + 3.0 / 10.0**0.7 + 0.3),
        # 30/100 + 3/100^0.7 + 0.3
        (100.0, 0.3 + 3.0 / 10.0**1.4 + 0.3),
    ],
)
def test_chosen_modified_reynolds_numbers(re_l, bracket):
    dp, voidage, rho, mu, L = 0.005, 0.5, 1000.0, 1e-3, 2.0
    vs = velocity_for_re_l(re_l, dp, voidage, rho, mu)
    # dP = 0.765/0.5^4.2 * bracket * rho*vs^2*L/dp
    expected = 0.765 / 0.5**4.2 * bracket * rho * vs**2 * L / dp
    assert Idelchik(dp, voidage, vs, rho, mu, L) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("voidage", [0.31, 0.4, 0.5, 0.65, 0.79])
@pytest.mark.parametrize("vs", [1e-4, 1e-2, 0.5])
def test_matches_equation_over_voidage_and_velocity(voidage, vs):
    # dP from the documented equations, evaluated in expected_dp
    args = (1e-3, voidage, vs, 998.0, 1e-3, 0.7)
    assert Idelchik(*args) == pytest.approx(expected_dp(*args), rel=1e-10)


def test_gas_case():
    # dp=3 mm, eps=0.38, air at vs=1.5 m/s, rho=1.2, mu=1.8e-5, L=0.25 m
    args = (3e-3, 0.38, 1.5, 1.2, 1.8e-5, 0.25)
    assert Idelchik(*args) == pytest.approx(expected_dp(*args), rel=1e-10)


def test_default_length_is_one_metre():
    args = (2e-3, 0.45, 0.02, 1000.0, 1e-3)
    assert Idelchik(*args) == pytest.approx(Idelchik(*args, L=1.0), rel=1e-12)
    assert Idelchik(*args) == pytest.approx(expected_dp(*args, L=1.0), rel=1e-10)


def test_pressure_drop_is_linear_in_length():
    args = (2e-3, 0.45, 0.02, 1000.0, 1e-3)
    # Equation is proportional to L, so L=3.5 gives 3.5 times L=1
    assert Idelchik(*args, L=3.5) == pytest.approx(3.5 * Idelchik(*args, L=1.0), rel=1e-12)


def test_low_reynolds_limit():
    dp, voidage, rho, mu = 1e-3, 0.4, 1000.0, 1.0
    vs = velocity_for_re_l(1e-8, dp, voidage, rho, mu)
    # Leading term: 0.765/eps^4.2 * 30/Re_l * rho*vs^2/dp
    leading = 0.765 / voidage**4.2 * 30.0 / 1e-8 * rho * vs**2 / dp
    # Next term relative size: (3/Re_l^0.7)/(30/Re_l) = 0.1*Re_l^0.3 = 4e-4
    assert Idelchik(dp, voidage, vs, rho, mu) == pytest.approx(leading, rel=1e-3)


def test_pressure_drop_increases_with_velocity():
    velocities = np.logspace(-5, 0, 30)
    results = [Idelchik(1e-3, 0.4, float(v), 1000.0, 1e-3) for v in velocities]
    assert np.all(np.diff(results) > 0)
