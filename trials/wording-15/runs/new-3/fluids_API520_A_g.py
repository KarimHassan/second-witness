import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# The documented equations use W [kg/h], P [kPa] and A [mm^2].
# C and F2 are not written out in the docstring. They are taken from API 520 Part 1 (SI):
#   C  = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)),  r = P2/P1
#   flow is critical if P2 <= P1*(2/(k+1))**(k/(k-1))
# The tolerance of 1e-3 covers the rounding of 0.03948 and 17.9.
REL = 1e-3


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


def test_documented_critical_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.0 mm^2
    A = API520_A_g(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)
    assert A == pytest.approx(3699.0e-6, rel=REL)


def test_documented_subcritical_example():
    # r = 532/670 = 0.79403; critical pressure = 670*0.58259 = 390.3 kPa < 532
    # The documented result of the equation is 4248 mm^2
    A = API520_A_g(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3,
                   P2=532E3)
    assert A == pytest.approx(4248.4e-6, rel=REL)
    # Full equation: 17.9*24270/(F2*0.975)*sqrt(348*0.9/(51*670*138))
    expected = subcritical_area(24270/3600., 348., 0.9, 51., 1.11, 670E3, 532E3)
    assert A == pytest.approx(expected, rel=REL)


def test_critical_air_hand_value():
    # C = 0.03948*sqrt(1.4*(1/1.2)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300*1/29) = 439.30 mm^2
    A = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6)
    assert A == pytest.approx(439.30e-6, rel=REL)


def test_subcritical_air_hand_value():
    # r = 0.8; F2 = sqrt(3.5*0.727038*0.061765/0.2) = 0.88648
    # A = 17.9*3600/(0.88648*0.975)*sqrt(300/(29*1000*200)) = 536.20 mm^2
    A = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=8e5)
    assert A == pytest.approx(536.20e-6, rel=REL)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.4, 1.67])
def test_critical_equation_over_k(k):
    # A = W/(C*0.975*P1)*sqrt(T*Z/M), P2 = atmospheric and P1 = 2000 kPa
    expected = critical_area(2.5, 400.0, 0.95, 44.0, k, 2e6)
    A = API520_A_g(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=2e6)
    assert A == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.4, 1.67])
@pytest.mark.parametrize("r", [0.7, 0.85, 0.97])
def test_subcritical_equation_over_k_and_pressure_ratio(k, r):
    # All ratios exceed the critical ratio, which is at most about 0.60 here
    # A = 17.9*W/(F2*0.975)*sqrt(T*Z/(M*P1*(P1-P2)))
    expected = subcritical_area(2.5, 400.0, 0.95, 44.0, k, 8e5, r*8e5)
    A = API520_A_g(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=8e5, P2=r*8e5)
    assert A == pytest.approx(expected, rel=REL)


def test_default_backpressure_gives_subcritical_flow_at_low_P1():
    # r = 101.325/150 = 0.6755 > critical ratio 0.5283 for k = 1.4
    expected = subcritical_area(1.0, 300.0, 1.0, 29.0, 1.4, 1.5e5, 101325.0)
    A = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1.5e5)
    assert A == pytest.approx(expected, rel=REL)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical equation; both are below 528 kPa
    A_low = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=1e5)
    A_high = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=4e5)
    assert A_low == pytest.approx(A_high, rel=1e-12)


def test_critical_correction_factors():
    # A is proportional to 1/(Kd*Kb*Kc)
    expected = critical_area(1.0, 300.0, 1.0, 29.0, 1.4, 1e6,
                             Kd=0.62, Kb=0.8, Kc=0.9)
    A = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6,
                   Kd=0.62, Kb=0.8, Kc=0.9)
    assert A == pytest.approx(expected, rel=REL)


def test_subcritical_correction_factors():
    # A is proportional to 1/(Kd*Kc); Kb is not in the sub-critical equation
    expected = subcritical_area(1.0, 300.0, 1.0, 29.0, 1.4, 1e6, 8e5,
                                Kd=0.62, Kc=0.9)
    A = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=8e5,
                   Kd=0.62, Kb=0.8, Kc=0.9)
    assert A == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("P2", [101325.0, 8e5])
def test_area_proportional_to_mass_flow(P2):
    # Both equations are linear in W
    A1 = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=P2)
    A3 = API520_A_g(m=3.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=P2)
    assert A3 == pytest.approx(3.0*A1, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 8e5])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((2*T)*Z/(M/2)) = 2*sqrt(T*Z/M)
    A1 = API520_A_g(m=1.0, T=300.0, Z=0.9, MW=40.0, k=1.3, P1=1e6, P2=P2)
    A2 = API520_A_g(m=1.0, T=600.0, Z=0.9, MW=20.0, k=1.3, P1=1e6, P2=P2)
    assert A2 == pytest.approx(2.0*A1, rel=1e-12)


# LOOKS WRONG: P2 is described as "built-up backpressure; the increase in pressure", but it should be the total absolute backpressure (atmospheric + superimposed + built-up), as the 101325 Pa default and P1 - P2 imply; passing only the increase gives a wrong flow regime and area.
# LOOKS WRONG: Kd = 0.62 is given for use "with a rupture disc", but API 520 uses 0.62 for sizing a rupture disk device without a PRV; a PRV with an upstream disk keeps Kd = 0.975 and uses Kc, so following the text oversizes the area by about 57%.
# LOOKS WRONG: the sub-critical equation is stated for every valve and has no Kb, but API 520 sizes balanced bellows valves in sub-critical flow with the critical equation and a manufacturer's Kb; following the text ignores that correction.
# LOOKS WRONG: C and F2 are used but never defined, so k appears in neither equation; their formulas in k and P2/P1, and the critical pressure criterion that selects the equation, should be stated, since the area cannot be computed without them.
# WORDING: "Units are interlally kg/hr" should read "Units are internally kg/hr".
