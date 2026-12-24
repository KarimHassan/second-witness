import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# Definitions from API 520 Part 1 (SI units: W kg/h, P kPa abs, A mm^2):
#   C  = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)),  r = P2/P1
#   Pcf = P1*(2/(k+1))**(k/(k-1)); flow is critical if P2 <= Pcf

EXAMPLE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670e3)
BASE = dict(m=1.0, T=300.0, Z=1.0, MW=25.0, k=1.4, P1=1.0e6)


def test_critical_api_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270*sqrt(348*0.9/51)/(0.024890*0.975*670) = 3699.0 mm^2
    assert API520_A_g(**EXAMPLE) == pytest.approx(3699.0e-6, rel=2e-4)


def test_subcritical_api_example():
    # r = 532/670 = 0.79403; F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **EXAMPLE) == pytest.approx(4248.3e-6, rel=2e-4)


def test_critical_diatomic_gas():
    # C = 0.03948*sqrt(1.4*(1/1.2)**6) = 0.027033
    # A = 3600*sqrt(300*1/25)/(0.027033*0.975*1000) = 473.14 mm^2
    assert API520_A_g(**BASE) == pytest.approx(473.14e-6, rel=2e-4)


def test_subcritical_diatomic_gas():
    # r = 0.8; F2 = sqrt(3.5*0.727037*0.061765/0.2) = 0.886479
    # A = 17.9*3600/(0.886479*0.975)*sqrt(300/(25*1000*200)) = 577.51 mm^2
    assert API520_A_g(P2=800e3, **BASE) == pytest.approx(577.51e-6, rel=2e-4)


@pytest.mark.parametrize("P2", [101325.0, 200e3, 400e3, 500e3])
def test_critical_area_independent_of_backpressure(P2):
    # Pcf = 1000*(2/2.4)**3.5 = 528.3 kPa, so all these P2 are critical
    # A = 473.14 mm^2, as in the diatomic critical case
    assert API520_A_g(P2=P2, **BASE) == pytest.approx(473.14e-6, rel=2e-4)


@pytest.mark.parametrize("P2", [550e3, 700e3, 900e3])
def test_subcritical_matches_equation(P2):
    # P2 > Pcf = 528.3 kPa
    # A = 17.9*3600/(F2*0.975)*sqrt(300*1/(25*1000*(1000 - P2/1000))) mm^2
    r = P2/1.0e6
    F2 = np.sqrt(1.4/0.4*r**(2/1.4)*(1 - r**(0.4/1.4))/(1 - r))
    expected = 17.9*3600/(F2*0.975)*np.sqrt(300/(25*1000*(1000 - P2/1000)))*1e-6
    assert API520_A_g(P2=P2, **BASE) == pytest.approx(expected, rel=2e-4)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in m in both equations, so 3*m gives 3*A
    args = dict(BASE, m=3.0)
    assert API520_A_g(P2=P2, **args) == pytest.approx(3*API520_A_g(P2=P2, **BASE), rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((4*300)*1/25) = 2*sqrt(300/25); likewise Z*4 doubles A, MW*4 halves A
    ref = API520_A_g(P2=P2, **BASE)
    assert API520_A_g(P2=P2, **dict(BASE, T=1200.0)) == pytest.approx(2*ref, rel=1e-10)
    assert API520_A_g(P2=P2, **dict(BASE, Z=4.0)) == pytest.approx(2*ref, rel=1e-10)
    assert API520_A_g(P2=P2, **dict(BASE, MW=100.0)) == pytest.approx(ref/2, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_inverse_in_Kd_and_Kc(P2):
    # A(Kd=0.62, Kc=0.9) = A(Kd=0.975, Kc=1)*0.975/(0.62*0.9)
    ref = API520_A_g(P2=P2, **BASE)
    result = API520_A_g(P2=P2, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(ref*0.975/(0.62*0.9), rel=1e-10)


def test_critical_area_inverse_in_Kb():
    # A = 473.14/0.8 = 591.43 mm^2
    assert API520_A_g(Kb=0.8, **BASE) == pytest.approx(591.43e-6, rel=2e-4)


def test_subcritical_area_does_not_use_Kb():
    # Kb is absent from the sub-critical equation: A stays 577.51 mm^2
    assert API520_A_g(P2=800e3, Kb=0.8, **BASE) == pytest.approx(577.51e-6, rel=2e-4)


def test_documented_mass_flux():
    # G = (24270/3600)/3699.0e-6 = 1822.6 kg/(s*m^2)
    assert EXAMPLE["m"]/API520_A_g(**EXAMPLE) == pytest.approx(1822.6, rel=2e-4)


# LOOKS WRONG: Kd is said to be 0.62 "when used with a rupture disc", but I expect 0.975 for a relief valve with or without a disk (with Kc applied) and 0.62 only for sizing a rupture disk with no relief valve, so following the text oversizes the area by a factor of 0.975/0.62.
# LOOKS WRONG: P2 is defined as built-up backpressure, the pressure increase during flow, but it should be the total absolute backpressure (superimposed plus built-up), as the atmospheric default implies; passing only the increase can give the wrong flow regime and area.
# LOOKS WRONG: the equations use C and F2 without defining them, so the dependence on k and on P2/P1 is missing; the API 520 expressions for C and F2 and the critical pressure criterion should be stated.

# WORDING: "interlally" should be "internally".
