import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


# The constants 0.03948 and 17.9 are rounded, so allow a small tolerance.
RTOL = 1e-3


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # API 520 SI units: W [kg/h], P1 [kPa], A [mm^2], then converted to m^2
    C = 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    A_mm2 = m * 3600.0 / (C * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW)
    return A_mm2 * 1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # F2 = sqrt(k/(k-1) * r^(2/k) * (1 - r^((k-1)/k)) / (1 - r)), r = P2/P1
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k)
                 * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    P1k, P2k = P1 / 1000.0, P2 / 1000.0
    A_mm2 = (17.9 * m * 3600.0 / (F2 * Kd * Kc)
             * np.sqrt(T * Z / (MW * P1k * (P1k - P2k))))
    return A_mm2 * 1e-6


def test_critical_documented_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)^(2.11/0.11)) = 0.02489
    # A = 24270/(0.02489*0.975*670)*sqrt(348*0.9/51) = 3699 mm^2
    A = API520_A_g(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)
    assert A == pytest.approx(3699e-6, rel=RTOL)


def test_subcritical_documented_example():
    # r = 532/670 = 0.7940, F2 = 0.8548
    # A = 17.9*24270/(0.8548*0.975)*sqrt(348*0.9/(51*670*138)) = 4248 mm^2
    A = API520_A_g(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3,
                   P2=532E3)
    assert A == pytest.approx(4248e-6, rel=RTOL)


def test_documented_mass_flux():
    # G = (24270/3600)/3699e-6 = 6.7417/0.003699 = 1822.6 kg/(s*m^2)
    m = 24270/3600.
    A = API520_A_g(m=m, T=348., Z=0.90, MW=51., k=1.11, P1=670E3)
    assert m / A == pytest.approx(1822.6, rel=RTOL)


@pytest.mark.parametrize("m,T,Z,MW,k,P1", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6),    # air
    (5.0, 450.0, 0.95, 18.02, 1.31, 2.5e6),  # steam-like vapor
    (0.2, 250.0, 0.85, 44.1, 1.13, 5.0e5),   # propane-like vapor
    (12.0, 320.0, 1.02, 2.016, 1.41, 8.0e6), # hydrogen
])
def test_critical_general_inputs(m, T, Z, MW, k, P1):
    # A = W/(C*Kd*P1*Kb*Kc)*sqrt(T*Z/M), evaluated in critical_area
    expected = critical_area(m, T, Z, MW, k, P1)
    assert API520_A_g(m, T, Z, MW, k, P1) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("m,T,Z,MW,k,P1,P2", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, 8.0e5),    # r = 0.80
    (5.0, 450.0, 0.95, 18.02, 1.31, 2.5e6, 2.25e6), # r = 0.90
    (0.2, 250.0, 0.85, 44.1, 1.13, 5.0e5, 3.5e5),   # r = 0.70
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.5e5, 101325.0), # r = 0.6755
])
def test_subcritical_general_inputs(m, T, Z, MW, k, P1, P2):
    # A = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2))), see subcritical_area
    expected = subcritical_area(m, T, Z, MW, k, P1, P2)
    A = API520_A_g(m, T, Z, MW, k, P1, P2=P2)
    assert A == pytest.approx(expected, rel=RTOL)


def test_critical_correction_factors():
    # A = critical_area with Kd*Kb*Kc = 0.62*0.8*0.9 in the denominator
    expected = critical_area(2.0, 350.0, 0.92, 30.0, 1.25, 1.2e6,
                             Kd=0.62, Kb=0.8, Kc=0.9)
    A = API520_A_g(2.0, 350.0, 0.92, 30.0, 1.25, 1.2e6, Kd=0.62, Kb=0.8, Kc=0.9)
    assert A == pytest.approx(expected, rel=RTOL)


def test_subcritical_correction_factors():
    # A = subcritical_area with Kd*Kc = 0.62*0.9 in the denominator
    expected = subcritical_area(2.0, 350.0, 0.92, 30.0, 1.25, 1.2e6, 1.0e6,
                                Kd=0.62, Kc=0.9)
    A = API520_A_g(2.0, 350.0, 0.92, 30.0, 1.25, 1.2e6, P2=1.0e6, Kd=0.62,
                   Kc=0.9)
    assert A == pytest.approx(expected, rel=RTOL)


def test_subcritical_area_does_not_depend_on_Kb():
    # Kb does not appear in the sub-critical equation: A(Kb=0.7) = A(Kb=1)
    args = (2.0, 350.0, 0.92, 30.0, 1.25, 1.2e6)
    A1 = API520_A_g(*args, P2=1.0e6, Kb=1.0)
    A2 = API520_A_g(*args, P2=1.0e6, Kb=0.7)
    assert A2 == pytest.approx(A1, rel=1e-12)


def test_critical_area_does_not_depend_on_backpressure():
    # P_cf = 1000 kPa*(2/2.4)^(1.4/0.4) = 528 kPa; both P2 values are below it
    args = (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6)
    A1 = API520_A_g(*args, P2=101325.0)
    A2 = API520_A_g(*args, P2=4.0e5)
    assert A2 == pytest.approx(A1, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 8.0e5])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in W in both equations: A(3m)/A(m) = 3
    A1 = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, P2=P2)
    A3 = API520_A_g(3.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, P2=P2)
    assert A3 == pytest.approx(3.0 * A1, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 8.0e5])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((600*0.8/20)/(300*1.0/40)) = sqrt(24/7.5) = sqrt(3.2)
    A1 = API520_A_g(1.0, 300.0, 1.0, 40.0, 1.4, 1.0e6, P2=P2)
    A2 = API520_A_g(1.0, 600.0, 0.8, 20.0, 1.4, 1.0e6, P2=P2)
    assert A2 / A1 == pytest.approx(np.sqrt(3.2), rel=1e-10)


# LOOKS WRONG: P2 is described as built-up backpressure (the increase in pressure during flow), I would expect total absolute backpressure (superimposed plus built-up), because the sub-critical equation uses P2/P1 and P1-P2 with absolute P1 and the default is atmospheric pressure.
# LOOKS WRONG: Kd = 0.62 is said to apply to a valve used with a rupture disc, I would expect 0.975 for a PRV with or without an upstream disc (with Kc for the combination) and 0.62 for sizing a rupture disk without a PRV, because that is how API 520 Part 1 assigns these coefficients.
