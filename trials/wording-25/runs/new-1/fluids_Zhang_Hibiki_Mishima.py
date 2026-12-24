import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

# Definitions used (laminar cases only, so no turbulent friction model is assumed):
#   G = m / (pi D^2 / 4); each phase flows alone: G_l = G (1-x), G_g = G x
#   Laminar Darcy: f = 64/Re, so dP_k = f (L/D) G_k^2 / (2 rho_k) = 32 mu_k G_k L / (rho_k D^2)
#   Co = sqrt(sigma / (g (rhol - rhog))) / D, g = 9.80665 m/s^2
#   dP = dP_l (1 + C/X + 1/X^2), X^2 = dP_l / dP_g

COEFFICIENTS = {"adiabatic vapor": 0.142, "adiabatic gas": 0.674, "flow boiling": 0.358}

# Re_l = 1061, Re_g = 1516
CASE_SMALL = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
                  mug=14e-6, sigma=0.0487, D=0.003)
# Re_l = 121, Re_g = 354
CASE_WATER_AIR = dict(m=0.0002, x=0.05, rhol=1000.0, rhog=1.2, mul=1e-3,
                      mug=1.8e-5, sigma=0.072, D=0.002)
# Re_l = 229, Re_g = 1061
CASE_WIDE = dict(m=0.001, x=0.1, rhol=800.0, rhog=20.0, mul=5e-4,
                 mug=1.2e-5, sigma=0.01, D=0.01)


def expected_laminar(case, flowtype, L=1.0):
    D = case["D"]
    G = case["m"] / (np.pi * D**2 / 4)
    dP_l = 32 * case["mul"] * G * (1 - case["x"]) * L / (case["rhol"] * D**2)
    dP_g = 32 * case["mug"] * G * case["x"] * L / (case["rhog"] * D**2)
    X = np.sqrt(dP_l / dP_g)
    Co = np.sqrt(case["sigma"] / (9.80665 * (case["rhol"] - case["rhog"]))) / D
    C = 21 * (1 - np.exp(-COEFFICIENTS[flowtype] / Co))
    return dP_l * (1 + C / X + 1 / X**2)


@pytest.mark.parametrize("flowtype, value", [
    # dP_l = 44.529, dP_g = 131.87, X = 0.58110, Co = 0.7777
    # C = 21(1-exp(-0.142/0.7777)) = 3.505; 44.529(1 + 6.031 + 2.961) = 445.0
    ("adiabatic vapor", 445.0),
    # C = 21(1-exp(-0.674/0.7777)) = 12.173; 44.529(1 + 20.948 + 2.961) = 1109.2
    ("adiabatic gas", 1109.2),
    # C = 21(1-exp(-0.358/0.7777)) = 7.747; 44.529(1 + 13.332 + 2.961) = 770.1
    ("flow boiling", 770.1),
])
def test_small_channel_each_flowtype(flowtype, value):
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **CASE_SMALL)
    assert result == pytest.approx(value, rel=1e-3)
    assert result == pytest.approx(expected_laminar(CASE_SMALL, flowtype), rel=5e-4)


@pytest.mark.parametrize("flowtype, value", [
    # dP_l = 483.83, dP_g = 381.97, X = 1.12546, Co = 1.3556
    # C = 2.088; 483.83(1 + 1.856 + 0.7895) = 1763.6
    ("adiabatic vapor", 1763.6),
    # C = 8.227; 483.83(1 + 7.310 + 0.7895) = 4402.7
    ("adiabatic gas", 4402.7),
    # C = 4.874; 483.83(1 + 4.331 + 0.7895) = 2961.2
    ("flow boiling", 2961.2),
])
def test_water_air_each_flowtype(flowtype, value):
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **CASE_WATER_AIR)
    assert result == pytest.approx(value, rel=1e-3)
    assert result == pytest.approx(expected_laminar(CASE_WATER_AIR, flowtype), rel=5e-4)


@pytest.mark.parametrize("flowtype", list(COEFFICIENTS))
def test_wide_channel_low_confinement(flowtype):
    # dP_l = 2.2918, dP_g = 0.24446, X = 3.0619, Co = 0.11434
    # vapor: C = 14.935; 2.2918(1 + 4.878 + 0.1067) = 13.715
    # gas and boiling use 0.674 and 0.358 in the same expression
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **CASE_WIDE)
    assert result == pytest.approx(expected_laminar(CASE_WIDE, flowtype), rel=5e-4)


def test_default_flowtype_is_adiabatic_vapor():
    # Same as the vapor case above: 445.0 Pa
    assert Zhang_Hibiki_Mishima(**CASE_SMALL) == pytest.approx(
        Zhang_Hibiki_Mishima(flowtype="adiabatic vapor", **CASE_SMALL), rel=1e-12)


def test_documented_example():
    # Hand calculation above gives 445.0; documented value is 444.9718476894804
    result = Zhang_Hibiki_Mishima(roughness=0.0, L=1.0, **CASE_SMALL)
    assert result == pytest.approx(444.9718476894804, rel=1e-9)


@pytest.mark.parametrize("L", [0.1, 2.5, 10.0])
def test_pressure_drop_proportional_to_length(L):
    # X and Co do not depend on L, so dP(L) = L * dP(1 m)
    result = Zhang_Hibiki_Mishima(L=L, **CASE_SMALL)
    assert result == pytest.approx(expected_laminar(CASE_SMALL, "adiabatic vapor", L=L), rel=5e-4)


def test_roughness_has_no_effect_in_laminar_flow():
    # f = 64/Re contains no roughness term, so the result stays 445.0 Pa
    result = Zhang_Hibiki_Mishima(roughness=1e-5, **CASE_SMALL)
    assert result == pytest.approx(expected_laminar(CASE_SMALL, "adiabatic vapor"), rel=5e-4)

# LOOKS WRONG: the C equations use `Co`, which is never defined; expected a stated definition such as the confinement (Laplace) number sqrt(sigma/(g(rhol-rhog)))/D, since `Co` can be read as a different dimensionless group.

# NOT SETTLED: the friction factor for turbulent single-phase flow is not given; which correlation and laminar-turbulent transition Reynolds number should be used for dP_l and dP_g?

# WORDING: "Zhang, Hibiki, Mishima and (2010) correlation" has a misplaced "and"; it should read "Zhang, Hibiki, and Mishima (2010) correlation".
