import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# API 520 Part 1, SI form: W [kg/h], P1 and P2 [kPa, absolute], A [mm^2].
#   C   = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   Pcf = P1*(2/(k+1))**(k/(k-1)); flow is critical if P2 <= Pcf
#   F2  = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)), r = P2/P1
# The function takes kg/s and Pa and returns m^2.
# The constants 0.03948 and 17.9 are rounded, hence REL.
REL = 5e-4


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    A_mm2 = m*3600.0/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    P1k, P2k = P1/1000.0, P2/1000.0
    A_mm2 = 17.9*m*3600.0/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*P1k*(P1k - P2k)))
    return A_mm2*1e-6


AIR = dict(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6)
HC = dict(m=24270/3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_api_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270*sqrt(348*0.9/51)/(0.024890*0.975*670) = 3699.0 mm^2
    assert API520_A_g(**HC) == pytest.approx(3699.0e-6, rel=REL)


def test_subcritical_api_example():
    # r = 532/670 = 0.79403; F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **HC) == pytest.approx(4248.3e-6, rel=REL)


def test_critical_diatomic_gas():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600*sqrt(300/29)/(0.027033*0.975*1000) = 439.31 mm^2
    assert API520_A_g(**AIR) == pytest.approx(439.31e-6, rel=REL)


def test_subcritical_diatomic_gas():
    # r = 0.8; F2 = sqrt(3.5*0.727037*0.061766/0.2) = 0.88649
    # A = 17.9*3600/(0.88649*0.975)*sqrt(300/(29*1000*200)) = 536.20 mm^2
    assert API520_A_g(P2=800e3, **AIR) == pytest.approx(536.20e-6, rel=REL)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.3, 1.67])
def test_critical_various_k(k):
    args = dict(AIR, k=k)
    # expected: m*3600/(C(k)*0.975*1000)*sqrt(300/29) mm^2
    assert API520_A_g(**args) == pytest.approx(critical_area(**args), rel=REL)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.4, 1.67])
@pytest.mark.parametrize("P2", [700e3, 850e3, 950e3])
def test_subcritical_various_k_and_backpressure(k, P2):
    args = dict(AIR, k=k)
    # expected: 17.9*3600/(F2*0.975)*sqrt(300/(29*1000*(1000 - P2/1000))) mm^2
    expected = subcritical_area(P2=P2, **args)
    assert API520_A_g(P2=P2, **args) == pytest.approx(expected, rel=REL)


def test_default_backpressure_low_upstream_pressure_is_subcritical():
    args = dict(AIR, P1=150e3)
    # Pcf = 150*(2/2.4)**3.5 = 79.24 kPa < 101.325 kPa, so subcritical
    expected = subcritical_area(P2=101325.0, **args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=REL)


def test_just_below_critical_pressure_uses_critical_equation():
    # Pcf = 1000*(2/2.4)**3.5 = 528.28 kPa; P2 = 520 kPa is critical
    # expected: 439.31/0.8 = 549.14 mm^2
    result = API520_A_g(P2=520e3, Kb=0.8, **AIR)
    assert result == pytest.approx(549.14e-6, rel=REL)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # Pcf = 528.28 kPa; P2 = 540 kPa is subcritical, so Kb does not appear
    expected = subcritical_area(P2=540e3, **AIR)
    result = API520_A_g(P2=540e3, Kb=0.8, **AIR)
    assert result == pytest.approx(expected, rel=REL)


def test_critical_area_independent_of_backpressure():
    # P2 is absent from the critical equation
    assert API520_A_g(P2=101325.0, **AIR) == pytest.approx(
        API520_A_g(P2=400e3, **AIR), rel=1e-12)


def test_critical_correction_factors():
    # A = 439.31*0.975/(0.62*0.8*0.9) = 959.48 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **AIR)
    assert result == pytest.approx(959.48e-6, rel=REL)


def test_subcritical_correction_factors():
    # A = 536.20*0.975/(0.62*0.9) = 936.90 mm^2
    result = API520_A_g(P2=800e3, Kd=0.62, Kc=0.9, **AIR)
    assert result == pytest.approx(936.90e-6, rel=REL)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in m in both equations: 3*m gives 3*A
    base = API520_A_g(P2=P2, **AIR)
    tripled = API520_A_g(P2=P2, **dict(AIR, m=3.0))
    assert tripled == pytest.approx(3.0*base, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((4T)*Z/M) = 2*sqrt(T*Z/M); likewise for Z = 4 and M = 29*4
    base = API520_A_g(P2=P2, **AIR)
    assert API520_A_g(P2=P2, **dict(AIR, T=1200.0)) == pytest.approx(2*base, rel=1e-12)
    assert API520_A_g(P2=P2, **dict(AIR, Z=4.0)) == pytest.approx(2*base, rel=1e-12)
    assert API520_A_g(P2=P2, **dict(AIR, MW=116.0)) == pytest.approx(base/2, rel=1e-12)


# LOOKS WRONG: P2 is described as built-up backpressure, "the increase in pressure during flow", but it should be the total absolute backpressure (superimposed plus built-up plus atmospheric), because the equation uses P1-P2, the default is 101325 Pa and P1 is absolute.
# LOOKS WRONG: Kd of 0.62 is said to apply "when used with a rupture disc", but API 520 uses 0.62 for sizing a rupture disk without a PRV; a PRV with an upstream disk keeps Kd = 0.975 and applies Kc.
