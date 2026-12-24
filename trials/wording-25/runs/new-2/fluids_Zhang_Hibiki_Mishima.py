import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

G = 9.80665  # standard gravity, m/s^2

COEFFS = {"adiabatic vapor": 0.142, "adiabatic gas": 0.674, "flow boiling": 0.358}

# Example inputs from the documentation. Both phases are laminar:
# Re_l = 4*0.00045/(pi*0.003*180e-6) = 1061
# Re_g = 4*0.00005/(pi*0.003*14e-6) = 1516
BASE = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
            sigma=0.0487, D=0.003, roughness=0.0, L=1.0)


def laminar_dp(m, rho, mu, D, L):
    # Darcy-Weisbach with f = 64/Re reduces to 128*mu*m*L/(pi*rho*D^4)
    return 128.0 * mu * m * L / (np.pi * rho * D**4)


def expected_dp(coeff, m, x, rhol, rhog, mul, mug, sigma, D, L=1.0, roughness=0.0):
    dp_l = laminar_dp(m * (1.0 - x), rhol, mul, D, L)
    dp_g = laminar_dp(m * x, rhog, mug, D, L)
    X = np.sqrt(dp_l / dp_g)
    Co = np.sqrt(sigma / (G * (rhol - rhog))) / D
    C = 21.0 * (1.0 - np.exp(-coeff / Co))
    return dp_l * (1.0 + C / X + 1.0 / X**2)


def test_documented_example():
    assert Zhang_Hibiki_Mishima(**BASE) == pytest.approx(444.9718476894804, rel=1e-9)


@pytest.mark.parametrize("flowtype, approx_value", [
    # dp_l = 44.53, dp_g = 131.87, X = 0.5811, Co = 0.7777
    # C = 21*(1-exp(-0.142/0.7777)) = 3.505; 44.53*(1+6.031+2.961) = 445.0
    ("adiabatic vapor", 445.0),
    # C = 21*(1-exp(-0.674/0.7777)) = 12.17; 44.53*(1+20.95+2.961) = 1109
    ("adiabatic gas", 1109.2),
    # C = 21*(1-exp(-0.358/0.7777)) = 7.748; 44.53*(1+13.33+2.961) = 770
    ("flow boiling", 770.1),
])
def test_each_flowtype(flowtype, approx_value):
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **BASE)
    assert result == pytest.approx(approx_value, rel=2e-3)
    assert result == pytest.approx(expected_dp(COEFFS[flowtype], **BASE), rel=1e-6)


def test_default_flowtype_is_adiabatic_vapor():
    # Documented default: 'adiabatic vapor', coefficient 0.142
    assert Zhang_Hibiki_Mishima(**BASE) == pytest.approx(
        expected_dp(0.142, **BASE), rel=1e-6)


@pytest.mark.parametrize("flowtype", list(COEFFS))
@pytest.mark.parametrize("case", [
    # Re_l = 302, Re_g = 884
    dict(m=0.001, x=0.05, rhol=1000.0, rhog=1.2, mul=1e-3, mug=1.8e-5,
         sigma=0.072, D=0.004),
    # Re_l = 541, Re_g = 1364
    dict(m=1e-4, x=0.15, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
         sigma=0.0487, D=0.001),
])
def test_other_laminar_conditions(case, flowtype):
    # Expected: dp_k = 128*mu_k*m_k/(pi*rho_k*D^4), then dp_l*(1 + C/X + 1/X^2)
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **case)
    assert result == pytest.approx(expected_dp(COEFFS[flowtype], **case), rel=1e-6)


def test_pressure_drop_scales_with_length():
    # dp_l and dp_g are both proportional to L, so X is unchanged
    inputs = dict(BASE, L=2.5)
    # 2.5 * 444.97 = 1112.43
    assert Zhang_Hibiki_Mishima(**inputs) == pytest.approx(
        2.5 * 444.9718476894804, rel=1e-9)


def test_laminar_result_independent_of_roughness():
    # f = 64/Re has no roughness term
    inputs = dict(BASE, roughness=1e-5)
    assert Zhang_Hibiki_Mishima(**inputs) == pytest.approx(444.9718476894804, rel=1e-9)


# LOOKS WRONG: the equations use `Co` without ever defining it, so it should be stated as the Laplace constant over diameter, sqrt(sigma/(g*(rhol-rhog)))/D, because C cannot be computed from the documentation alone and `Co` is easily read as a different dimensionless group.

# NOT SETTLED: turbulent single-phase pressure drops depend on the friction factor model and laminar transition Reynolds number; which correlation and transition should be used for dP_l and dP_g?

# WORDING: "Zhang, Hibiki, Mishima and (2010) correlation" has a stray "and", and it should read "Zhang, Hibiki, and Mishima (2010) correlation".
