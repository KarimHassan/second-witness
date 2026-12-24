import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

G0 = 9.80665  # standard gravity, m/s^2

# Documented example. Both phases are laminar, so f = 64/Re is unambiguous.
BASE = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6, mug=14e-6,
            sigma=0.0487, D=0.003, roughness=0.0, L=1.0)

# Second laminar case (Re_l about 102, Re_g about 1273)
OTHER = dict(m=0.0005, x=0.2, rhol=1000.0, rhog=5.0, mul=1e-3, mug=2e-5,
             sigma=0.07, D=0.005, roughness=0.0, L=2.5)

COEFFS = {"adiabatic vapor": 0.142,
          "adiabatic gas": 0.674,
          "flow boiling": 0.358}


def laminar_expected(p, a):
    """Documented equations with each phase flowing alone and f = 64/Re."""
    area = np.pi * p["D"]**2 / 4.0
    Gl = p["m"] * (1.0 - p["x"]) / area
    Gg = p["m"] * p["x"] / area
    assert Gl * p["D"] / p["mul"] < 2000
    assert Gg * p["D"] / p["mug"] < 2000
    # dP = (64/Re)*(L/D)*G^2/(2*rho) = 32*mu*G*L/(rho*D^2)
    dPl = 32.0 * p["mul"] * Gl * p["L"] / (p["rhol"] * p["D"]**2)
    dPg = 32.0 * p["mug"] * Gg * p["L"] / (p["rhog"] * p["D"]**2)
    X = np.sqrt(dPl / dPg)
    # Co = sqrt(sigma/(g*(rhol - rhog)))/D
    Co = np.sqrt(p["sigma"] / (G0 * (p["rhol"] - p["rhog"]))) / p["D"]
    C = 21.0 * (1.0 - np.exp(-a / Co))
    return dPl * (1.0 + C / X + 1.0 / X**2)


def test_documented_example():
    # dPl = 44.5286, dPg = 131.875, X^2 = 0.337658, Co = 0.777690
    # C = 21*(1 - exp(-0.142/0.777690)) = 3.50473
    # phi^2 = 1 + 3.50473/0.581084 + 1/0.337658 = 9.99295
    # dP = 44.5286*9.99295 = 444.972
    assert Zhang_Hibiki_Mishima(**BASE) == pytest.approx(444.9718476894804, rel=1e-6)


def test_default_flowtype_is_adiabatic_vapor():
    # Signature default: flowtype='adiabatic vapor'
    default = Zhang_Hibiki_Mishima(**BASE)
    explicit = Zhang_Hibiki_Mishima(flowtype="adiabatic vapor", **BASE)
    assert default == pytest.approx(explicit, rel=1e-12)


def test_adiabatic_gas_value():
    # C = 21*(1 - exp(-0.674/0.777690)) = 12.1727
    # phi^2 = 1 + 12.1727/0.581084 + 2.96158 = 24.9098
    # dP = 44.5286*24.9098 = 1109.20
    result = Zhang_Hibiki_Mishima(flowtype="adiabatic gas", **BASE)
    assert result == pytest.approx(1109.20, rel=1e-4)


def test_flow_boiling_value():
    # C = 21*(1 - exp(-0.358/0.777690)) = 7.74751
    # phi^2 = 1 + 7.74751/0.581084 + 2.96158 = 17.2944
    # dP = 44.5286*17.2944 = 770.10
    result = Zhang_Hibiki_Mishima(flowtype="flow boiling", **BASE)
    assert result == pytest.approx(770.10, rel=1e-4)


@pytest.mark.parametrize("flowtype", list(COEFFS))
@pytest.mark.parametrize("params", [BASE, OTHER])
def test_matches_documented_equations(params, flowtype):
    # Arithmetic is carried out step by step in laminar_expected
    expected = laminar_expected(params, COEFFS[flowtype])
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **params)
    assert result == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("flowtype", list(COEFFS))
def test_pressure_drop_proportional_to_length(flowtype):
    # dPl and dPg are both proportional to L, so X is unchanged and dP scales with L
    one = Zhang_Hibiki_Mishima(flowtype=flowtype, **BASE)
    three = Zhang_Hibiki_Mishima(flowtype=flowtype, **dict(BASE, L=3.0))
    assert three == pytest.approx(3.0 * one, rel=1e-10)


def test_roughness_has_no_effect_in_laminar_flow():
    # Laminar f = 64/Re does not depend on roughness
    smooth = Zhang_Hibiki_Mishima(**BASE)
    rough = Zhang_Hibiki_Mishima(**dict(BASE, roughness=1e-5))
    assert rough == pytest.approx(smooth, rel=1e-10)


# NOT SETTLED: the single-phase friction factor for turbulent dP_l and dP_g is not stated; should it be Blasius, Colebrook (using roughness) or another, and at what Reynolds number does it replace 64/Re?
