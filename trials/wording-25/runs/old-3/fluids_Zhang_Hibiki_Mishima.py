import numpy as np
import pytest

from fluids.two_phase import Zhang_Hibiki_Mishima

# Definitions used for the expected values (both phases laminar in every case):
#   dP_k = (64/Re_k) * (L/D) * G_k**2 / (2*rho_k),  Re_k = G_k*D/mu_k
#   G_l = m*(1-x)/A,  G_g = m*x/A,  A = pi*D**2/4
#   Co = sqrt(sigma/(g*(rhol-rhog)))/D,  g = 9.80665
#   dP = dP_l*(1 + C/X + 1/X**2),  X**2 = dP_l/dP_g

BASE = dict(m=0.0005, x=0.1, rhol=915.0, rhog=2.67, mul=180e-6,
            mug=14e-6, sigma=0.0487, D=0.003, roughness=0.0, L=1.0)

SECOND = dict(m=0.0002, x=0.2, rhol=1000.0, rhog=1.2, mul=1e-3,
              mug=1.8e-5, sigma=0.072, D=0.002, roughness=0.0, L=1.0)

COEFFICIENTS = {'adiabatic vapor': 0.142,
                'adiabatic gas': 0.674,
                'flow boiling': 0.358}


def expected_laminar(coef, m, x, rhol, rhog, mul, mug, sigma, D, L, **kwargs):
    A = np.pi*D**2/4
    Gl = m*(1 - x)/A
    Gg = m*x/A
    Rel = Gl*D/mul
    Reg = Gg*D/mug
    assert Rel < 2000 and Reg < 2000
    dPl = 64/Rel*L/D*Gl**2/(2*rhol)
    dPg = 64/Reg*L/D*Gg**2/(2*rhog)
    X = np.sqrt(dPl/dPg)
    Co = np.sqrt(sigma/(9.80665*(rhol - rhog)))/D
    C = 21*(1 - np.exp(-coef/Co))
    return dPl*(1 + C/X + 1/X**2)


def test_documented_example():
    args = dict(BASE)
    assert Zhang_Hibiki_Mishima(**args) == pytest.approx(444.9718476894804, rel=1e-6)


def test_base_adiabatic_vapor_hand_value():
    # Re_l = 1061.03, dP_l = 44.529; Re_g = 1515.76, dP_g = 131.875
    # X**2 = 0.33766, X = 0.58109; Co = 0.77769
    # C = 21*(1 - exp(-0.142/0.77769)) = 3.5047
    # phi2 = 1 + 3.5047/0.58109 + 1/0.33766 = 9.9928
    # dP = 44.529*9.9928 = 444.97
    result = Zhang_Hibiki_Mishima(flowtype='adiabatic vapor', **BASE)
    assert result == pytest.approx(444.97, rel=5e-4)


def test_base_adiabatic_gas_hand_value():
    # C = 21*(1 - exp(-0.674/0.77769)) = 12.173
    # phi2 = 1 + 12.173/0.58109 + 2.9615 = 24.910
    # dP = 44.529*24.910 = 1109.2
    result = Zhang_Hibiki_Mishima(flowtype='adiabatic gas', **BASE)
    assert result == pytest.approx(1109.2, rel=5e-4)


def test_base_flow_boiling_hand_value():
    # C = 21*(1 - exp(-0.358/0.77769)) = 7.7475
    # phi2 = 1 + 7.7475/0.58109 + 2.9615 = 17.294
    # dP = 44.529*17.294 = 770.08
    result = Zhang_Hibiki_Mishima(flowtype='flow boiling', **BASE)
    assert result == pytest.approx(770.08, rel=5e-4)


def test_second_case_adiabatic_gas_hand_value():
    # Re_l = 101.86, dP_l = 407.44; Re_g = 1414.7, dP_g = 1527.9
    # X**2 = 0.26666, X = 0.51640; Co = 1.3556
    # C = 21*(1 - exp(-0.674/1.3556)) = 8.227
    # phi2 = 1 + 8.227/0.51640 + 1/0.26666 = 20.682
    # dP = 407.44*20.682 = 8427
    result = Zhang_Hibiki_Mishima(flowtype='adiabatic gas', **SECOND)
    assert result == pytest.approx(8427.0, rel=1e-3)


@pytest.mark.parametrize('flowtype', sorted(COEFFICIENTS))
@pytest.mark.parametrize('case', [BASE, SECOND])
def test_matches_documented_equation(flowtype, case):
    # Arithmetic: dP_l*(1 + C/X + 1/X**2), C = 21*(1 - exp(-coef/Co))
    expected = expected_laminar(COEFFICIENTS[flowtype], **case)
    result = Zhang_Hibiki_Mishima(flowtype=flowtype, **case)
    assert result == pytest.approx(expected, rel=5e-4)


def test_default_flowtype_is_adiabatic_vapor():
    # Signature default is 'adiabatic vapor', so both calls give 444.97
    assert Zhang_Hibiki_Mishima(**BASE) == pytest.approx(
        Zhang_Hibiki_Mishima(flowtype='adiabatic vapor', **BASE), rel=1e-12)


def test_pressure_drop_proportional_to_length():
    # dP_l and dP_g scale with L, so X is unchanged: dP(2.5 m) = 2.5*444.97 = 1112.43
    args = dict(BASE, L=2.5)
    assert Zhang_Hibiki_Mishima(**args) == pytest.approx(1112.43, rel=5e-4)


def test_roughness_has_no_effect_in_laminar_flow():
    # Laminar f = 64/Re has no roughness term, so dP stays 444.97
    args = dict(BASE, roughness=1e-5)
    assert Zhang_Hibiki_Mishima(**args) == pytest.approx(444.97, rel=5e-4)


# NOT SETTLED: the single-phase friction factor outside laminar flow is not specified; which turbulent correlation and laminar-turbulent transition Reynolds number should be used for dP_l and dP_g?
