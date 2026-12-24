import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# API 520 Part 1 definitions, with W [kg/h], P [kPa] and A [mm^2]:
#   C   = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2  = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)),  r = P2/P1
#   Pcf = P1*(2/(k+1))**(k/(k-1)); flow is critical when P2 <= Pcf
# Inputs are in kg/s and Pa: W = m*3600, P_kPa = P/1000, A_m2 = A_mm2/1e6


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    W = m * 3600.0
    return W / (C * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW) / 1e6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k)
                 * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    W = m * 3600.0
    P1k, P2k = P1 / 1000.0, P2 / 1000.0
    return (17.9 * W / (F2 * Kd * Kc)
            * np.sqrt(T * Z / (MW * P1k * (P1k - P2k))) / 1e6)


BASE = dict(m=24270 / 3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_worked_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**19.1818) = 0.03948*0.630447 = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51)
    #   = 1492.67*2.47814 = 3699.0 mm^2
    result = API520_A_g(**BASE)
    assert result == pytest.approx(0.0036990, rel=1e-4)
    assert result == pytest.approx(critical_area(**BASE), rel=1e-6)


def test_subcritical_worked_example():
    # r = 532/670 = 0.794030; F2 = sqrt(10.0909*0.659973*0.022597/0.205970) = 0.854774
    # A = 17.9*24270/(0.854774*0.975)*sqrt(313.2/(51*670*138))
    #   = 521275*0.0081498 = 4248.3 mm^2
    result = API520_A_g(P2=532e3, **BASE)
    assert result == pytest.approx(0.0042483, rel=1e-4)
    assert result == pytest.approx(subcritical_area(P2=532e3, **BASE), rel=1e-6)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.667])
def test_critical_various_k(k):
    args = dict(m=2.0, T=400.0, Z=0.95, MW=29.0, k=k, P1=1.2e6)
    # P2 = atmospheric is well below Pcf (about 0.49 to 0.60 of 1200 kPa)
    # A = 7200/(C*0.975*1200)*sqrt(400*0.95/29) / 1e6, C from k
    assert API520_A_g(**args) == pytest.approx(critical_area(**args), rel=1e-6)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.667])
def test_subcritical_various_k(k):
    args = dict(m=2.0, T=400.0, Z=0.95, MW=29.0, k=k, P1=1.2e6, P2=900e3)
    # r = 0.75, above the critical ratio for every k here
    # A = 17.9*7200/(F2*0.975)*sqrt(400*0.95/(29*1200*300)) / 1e6
    assert API520_A_g(**args) == pytest.approx(subcritical_area(**args), rel=1e-6)


def test_just_below_critical_pressure_uses_critical_equation():
    # Pcf = 670*(2/2.11)**(1.11/0.11) = 670*0.582587 = 390.33 kPa
    # P2 = 385 kPa < Pcf, so A = 3699.0 mm^2 as in the critical example
    assert API520_A_g(P2=385e3, **BASE) == pytest.approx(
        critical_area(**BASE), rel=1e-6)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # P2 = 395 kPa > Pcf = 390.33 kPa, so the F2 equation applies
    assert API520_A_g(P2=395e3, **BASE) == pytest.approx(
        subcritical_area(P2=395e3, **BASE), rel=1e-6)


def test_default_P2_is_atmospheric_in_subcritical_flow():
    args = dict(BASE, P1=150e3)
    # r = 101325/150000 = 0.6755 > 0.5826, so flow is subcritical
    expected = subcritical_area(P2=101325.0, **args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=1e-6)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical equation
    assert API520_A_g(P2=101325.0, **BASE) == pytest.approx(
        API520_A_g(P2=300e3, **BASE), rel=1e-12)


def test_critical_correction_factors():
    # A = 3699.0/(0.975*... ) rescaled: Kd 0.975 -> 0.8, Kb = 0.85, Kc = 0.9
    # A = 3699.0*(0.975/0.8)/(0.85*0.9) = 5892.8 mm^2
    result = API520_A_g(Kd=0.8, Kb=0.85, Kc=0.9, **BASE)
    expected = critical_area(Kd=0.8, Kb=0.85, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=1e-6)
    assert result == pytest.approx(0.0058928, rel=1e-4)


def test_subcritical_correction_factors():
    # A = 4248.3*(0.975/0.8)/0.9 = 5753.0 mm^2
    result = API520_A_g(P2=532e3, Kd=0.8, Kc=0.9, **BASE)
    expected = subcritical_area(P2=532e3, Kd=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=1e-6)
    assert result == pytest.approx(0.0057530, rel=1e-4)


def test_subcritical_does_not_use_Kb():
    # Kb is absent from the subcritical equation, so A stays 4248.3 mm^2
    assert API520_A_g(P2=532e3, Kb=0.8, **BASE) == pytest.approx(
        subcritical_area(P2=532e3, **BASE), rel=1e-6)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in m in both equations: 3*m gives 3*A
    one = API520_A_g(P2=P2, **BASE)
    three = API520_A_g(P2=P2, **dict(BASE, m=3 * BASE["m"]))
    assert three == pytest.approx(3 * one, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # 4*T and the same Z, M gives sqrt(4) = 2 times the area
    one = API520_A_g(P2=P2, **BASE)
    hot = API520_A_g(P2=P2, **dict(BASE, T=4 * BASE["T"]))
    assert hot == pytest.approx(2 * one, rel=1e-12)


def test_documented_mass_flux():
    # G = (24270/3600)/0.0036990461 = 6.741667/0.0036990461 = 1822.54 kg/(s*m^2)
    assert BASE["m"] / API520_A_g(**BASE) == pytest.approx(1822.54, rel=1e-5)

# LOOKS WRONG: P2 is described as the built-up backpressure, an "increase in pressure", I would expect the total absolute backpressure (superimposed plus built-up), because P1-P2 needs both on the same basis and the default is atmospheric.
# LOOKS WRONG: Kd is said to be 0.62 when used with a rupture disc, I would expect 0.975 for a relief valve with an upstream disk (with Kc applied) and 0.62 for sizing a rupture disk without a relief valve, as API 520 distinguishes these.
# LOOKS WRONG: C and F2 appear in the equations but are never defined, and the critical-flow criterion is not given, I would expect all three because k and P2 act only through them.

# WORDING: "interlally" should be "internally".
