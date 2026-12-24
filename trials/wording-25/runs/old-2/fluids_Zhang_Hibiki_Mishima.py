import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

G0 = 9.80665  # standard gravity, m/s^2

COEFFICIENTS = {
    "adiabatic vapor": 0.142,
    "adiabatic gas": 0.674,
    "flow boiling": 0.358,
}

# Case A is the documented example; both phases are laminar
# (Re_l = 1061, Re_g = 1516).
CASE_A = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
              mug=14e-6, sigma=0.0487, D=0.003)

# Case B: both phases are laminar (Re_l = 44.6, Re_g = 1061).
CASE_B = dict(m=0.00005, x=0.3, rhol=1000.0, rhog=1.2, mul=1e-3,
              mug=1.8e-5, sigma=0.072, D=0.001)


def laminar_dp(mass_flow, rho, mu, D, L):
    G = mass_flow / (np.pi / 4.0 * D**2)
    Re = G * D / mu
    assert Re < 2000.0  # the hand calculation is valid for laminar flow only
    return (64.0 / Re) * (L / D) * G**2 / (2.0 * rho)


def expected_dp(flowtype, m, x, rhol, rhog, mul, mug, sigma, D, L=1.0):
    dp_l = laminar_dp(m * (1.0 - x), rhol, mul, D, L)
    dp_g = laminar_dp(m * x, rhog, mug, D, L)
    X = np.sqrt(dp_l / dp_g)
    Co = np.sqrt(sigma / (G0 * (rhol - rhog))) / D
    C = 21.0 * (1.0 - np.exp(-COEFFICIENTS[flowtype] / Co))
    return dp_l * (1.0 + C / X + 1.0 / X**2)


def test_documented_example():
    # dP_l = 44.53, dP_g = 131.88, X = 0.5811, Co = 0.7777
    # C = 21*(1 - exp(-0.142/0.7777)) = 3.505
    # dP = 44.53*(1 + 3.505/0.5811 + 1/0.3377) = 444.97
    result = Zhang_Hibiki_Mishima(roughness=0.0, L=1.0, **CASE_A)
    assert result == pytest.approx(444.9718476894804, rel=1e-9)


@pytest.mark.parametrize("flowtype, value", [
    # 44.53*(1 + 3.505/0.5811 + 2.962) = 444.97
    ("adiabatic vapor", 444.97),
    # C = 21*(1 - exp(-0.674/0.7777)) = 12.17
    # 44.53*(1 + 12.17/0.5811 + 2.962) = 1109.2
    ("adiabatic gas", 1109.2),
    # C = 21*(1 - exp(-0.358/0.7777)) = 7.748
    # 44.53*(1 + 7.748/0.5811 + 2.962) = 770.1
    ("flow boiling", 770.1),
])
def test_each_flowtype_case_a(flowtype, value):
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **CASE_A)
    assert result == pytest.approx(value, rel=1e-3)
    # same arithmetic at full precision
    assert result == pytest.approx(expected_dp(flowtype, **CASE_A), rel=1e-8)


@pytest.mark.parametrize("flowtype, value", [
    # dP_l = 1426.0, dP_g = 9167.5, X = 0.3944, Co = 2.711
    # C = 21*(1 - exp(-0.142/2.711)) = 1.072
    # 1426.0*(1 + 1.072/0.3944 + 6.429) = 14468
    ("adiabatic vapor", 14468.0),
    # C = 21*(1 - exp(-0.674/2.711)) = 4.622
    # 1426.0*(1 + 4.622/0.3944 + 6.429) = 27305
    ("adiabatic gas", 27305.0),
    # C = 21*(1 - exp(-0.358/2.711)) = 2.598
    # 1426.0*(1 + 2.598/0.3944 + 6.429) = 19985
    ("flow boiling", 19985.0),
])
def test_each_flowtype_case_b(flowtype, value):
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **CASE_B)
    assert result == pytest.approx(value, rel=1e-3)
    # same arithmetic at full precision
    assert result == pytest.approx(expected_dp(flowtype, **CASE_B), rel=1e-8)


def test_default_flowtype_is_adiabatic_vapor():
    # the documented signature gives 'adiabatic vapor' as the default
    default = Zhang_Hibiki_Mishima(**CASE_B)
    explicit = Zhang_Hibiki_Mishima(flowtype="adiabatic vapor", **CASE_B)
    assert default == pytest.approx(explicit, rel=1e-12)


@pytest.mark.parametrize("flowtype", list(COEFFICIENTS))
def test_pressure_drop_proportional_to_length(flowtype):
    # dP_l and dP_g scale with L, so X and phi_l^2 do not change:
    # dP(L=2.5) = 2.5*dP(L=1)
    short = Zhang_Hibiki_Mishima(L=1.0, flowtype=flowtype, **CASE_A)
    long = Zhang_Hibiki_Mishima(L=2.5, flowtype=flowtype, **CASE_A)
    assert long == pytest.approx(2.5 * short, rel=1e-10)


def test_roughness_has_no_effect_in_laminar_flow():
    # laminar Darcy friction factor is 64/Re, independent of roughness
    smooth = Zhang_Hibiki_Mishima(roughness=0.0, **CASE_A)
    rough = Zhang_Hibiki_Mishima(roughness=1e-5, **CASE_A)
    assert rough == pytest.approx(smooth, rel=1e-10)


# NOT SETTLED: the turbulent friction factor and laminar-turbulent criterion for dP_l and dP_g are not stated; should they follow the paper's own relations, Colebrook, or another correlation?
