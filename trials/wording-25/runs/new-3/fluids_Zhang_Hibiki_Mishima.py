import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

G0 = 9.80665  # standard gravity, m/s^2

# All cases below keep both phase-alone Reynolds numbers laminar (< 2000), so
# the Darcy friction factor is 64/Re and no turbulent correlation is assumed.
CASE_A = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
              mug=14e-6, sigma=0.0487, D=0.003)
CASE_B = dict(m=0.0002, x=0.2, rhol=1000.0, rhog=1.2, mul=1e-3,
              mug=1.8e-5, sigma=0.072, D=0.002)

COEFFICIENTS = {"adiabatic vapor": 0.142,
                "adiabatic gas": 0.674,
                "flow boiling": 0.358}


def expected_dP(coeff, m, x, rhol, rhog, mul, mug, sigma, D, L=1.0):
    G = m / (np.pi * D**2 / 4.0)
    # Laminar Darcy-Weisbach: (64/Re)(L/D)(G_k^2/(2 rho)) = 32 mu G_k L/(rho D^2)
    dP_l = 32.0 * mul * G * (1.0 - x) * L / (rhol * D**2)
    dP_g = 32.0 * mug * G * x * L / (rhog * D**2)
    X = np.sqrt(dP_l / dP_g)
    Co = np.sqrt(sigma / (G0 * (rhol - rhog))) / D  # confinement number
    C = 21.0 * (1.0 - np.exp(-coeff / Co))
    return dP_l * (1.0 + C / X + 1.0 / X**2)


@pytest.mark.parametrize("case", [CASE_A, CASE_B])
def test_cases_are_laminar(case):
    G = case["m"] / (np.pi * case["D"]**2 / 4.0)
    Re_l = G * (1.0 - case["x"]) * case["D"] / case["mul"]  # A: 1061, B: 102
    Re_g = G * case["x"] * case["D"] / case["mug"]  # A: 1516, B: 1415
    assert Re_l < 2000.0
    assert Re_g < 2000.0


def test_adiabatic_vapor_hand_value():
    # G = 70.736; dP_l = 44.529; dP_g = 131.875; X^2 = 0.33766; X = 0.58109
    # Co = sqrt(0.0487/(9.80665*912.33))/0.003 = 0.77769
    # C = 21*(1 - exp(-0.142/0.77769)) = 3.5047
    # dP = 44.529*(1 + 3.5047/0.58109 + 1/0.33766) = 444.97
    result = Zhang_Hibiki_Mishima(flowtype="adiabatic vapor", **CASE_A)
    assert result == pytest.approx(444.97, rel=1e-4)


def test_adiabatic_gas_hand_value():
    # C = 21*(1 - exp(-0.674/0.77769)) = 12.173
    # dP = 44.529*(1 + 12.173/0.58109 + 2.9615) = 1109.2
    result = Zhang_Hibiki_Mishima(flowtype="adiabatic gas", **CASE_A)
    assert result == pytest.approx(1109.2, rel=1e-3)


def test_flow_boiling_hand_value():
    # C = 21*(1 - exp(-0.358/0.77769)) = 7.748
    # dP = 44.529*(1 + 7.748/0.58109 + 2.9615) = 770.1
    result = Zhang_Hibiki_Mishima(flowtype="flow boiling", **CASE_A)
    assert result == pytest.approx(770.1, rel=1e-3)


@pytest.mark.parametrize("flowtype", list(COEFFICIENTS))
@pytest.mark.parametrize("case", [CASE_A, CASE_B])
def test_matches_documented_equation(case, flowtype):
    # dP = dP_l*(1 + C/X + 1/X^2), C = 21*(1 - exp(-coefficient/Co))
    expected = expected_dP(COEFFICIENTS[flowtype], **case)
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **case)
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_flowtype_is_adiabatic_vapor():
    # default uses coefficient 0.142
    expected = expected_dP(0.142, **CASE_B)
    assert Zhang_Hibiki_Mishima(**CASE_B) == pytest.approx(expected, rel=1e-6)


def test_pressure_drop_proportional_to_length():
    # dP_l and dP_g both scale with L, so X is unchanged and dP(2.5) = 2.5*dP(1)
    expected = 2.5 * expected_dP(0.142, **CASE_A)
    result = Zhang_Hibiki_Mishima(L=2.5, **CASE_A)
    assert result == pytest.approx(expected, rel=1e-6)


def test_roughness_has_no_effect_in_laminar_flow():
    # f = 64/Re does not depend on roughness
    expected = expected_dP(0.142, **CASE_A)
    result = Zhang_Hibiki_Mishima(roughness=1e-5, **CASE_A)
    assert result == pytest.approx(expected, rel=1e-6)


# LOOKS WRONG: the equations use Co but never define it, I would expect Co = sqrt(sigma/(g*(rhol-rhog)))/D to be stated, because every value of C depends on it.

# NOT SETTLED: turbulent friction factor for dP_l and dP_g: which correlation and which laminar-turbulent transition Reynolds number should be used?

# WORDING: "Zhang, Hibiki, Mishima and (2010)", should be "Zhang, Hibiki, and Mishima (2010)".
