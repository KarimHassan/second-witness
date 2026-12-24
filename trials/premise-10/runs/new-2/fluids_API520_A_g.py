import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


def coefficient_C(k):
    # API 520 Part 1, SI units: C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    return 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))


def expected_critical(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # The documented equation in kg/h, kPa and mm^2, converted to m^2
    W = m * 3600.0
    P1_kPa = P1 / 1000.0
    A_mm2 = W / (coefficient_C(k) * Kd * P1_kPa * Kb * Kc) * np.sqrt(T * Z / MW)
    return A_mm2 * 1e-6


def expected_subcritical(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # API 520: r = P2/P1
    # F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k)) / (1 - r))
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k) * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    W = m * 3600.0
    P1_kPa = P1 / 1000.0
    P2_kPa = P2 / 1000.0
    A_mm2 = 17.9 * W / (F2 * Kd * Kc) * np.sqrt(T * Z / (MW * P1_kPa * (P1_kPa - P2_kPa)))
    return A_mm2 * 1e-6


EXAMPLE = dict(m=24270 / 3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)
AIR = dict(m=1.0, T=300.0, Z=1.0, MW=28.97, k=1.4, P1=1000e3)


def test_critical_documented_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.90/51) = 3699.0 mm^2
    assert API520_A_g(**EXAMPLE) == pytest.approx(3699.05e-6, rel=2e-4)


def test_subcritical_documented_example():
    # r = 532/670 = 0.79403, F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.90/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **EXAMPLE) == pytest.approx(4248.3e-6, rel=2e-4)


def test_critical_air():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300/28.97) = 439.53 mm^2
    assert API520_A_g(**AIR) == pytest.approx(439.53e-6, rel=2e-4)


def test_subcritical_air():
    # r = 0.8, F2 = 0.88648
    # A = 17.9*3600/(0.88648*0.975)*sqrt(300/(28.97*1000*200)) = 536.47 mm^2
    assert API520_A_g(P2=800e3, **AIR) == pytest.approx(536.47e-6, rel=2e-4)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.3, 1.67])
def test_critical_various_k(k):
    args = dict(AIR, k=k)
    # A = 3600/(C(k)*0.975*1000)*sqrt(300/28.97), C(k) from coefficient_C
    assert API520_A_g(**args) == pytest.approx(expected_critical(**args), rel=2e-4)


@pytest.mark.parametrize("k,P2", [(1.05, 700e3), (1.2, 650e3), (1.4, 600e3), (1.4, 950e3), (1.67, 750e3)])
def test_subcritical_various_k_and_backpressure(k, P2):
    args = dict(AIR, k=k)
    # every P2 exceeds P1*(2/(k+1))**(k/(k-1)), so the flow is sub-critical
    # A = 17.9*3600/(F2*0.975)*sqrt(300/(28.97*1000*(1000-P2/1000)))
    expected = expected_subcritical(P2=P2, **args)
    assert API520_A_g(P2=P2, **args) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("P2", [101325.0, 200e3, 400e3, 500e3])
def test_critical_area_independent_of_backpressure(P2):
    # critical pressure = 1000*(2/2.4)**3.5 = 528.3 kPa; every P2 is below it
    # A = 439.53 mm^2, as in test_critical_air
    assert API520_A_g(P2=P2, **AIR) == pytest.approx(439.53e-6, rel=2e-4)


def test_critical_correction_factors():
    # A = 439.53*0.975/(0.62*0.8*0.9) = 959.99 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **AIR)
    expected = expected_critical(Kd=0.62, Kb=0.8, Kc=0.9, **AIR)
    assert result == pytest.approx(expected, rel=2e-4)


def test_subcritical_correction_factors():
    # A = 536.47*0.975/(0.62*0.9) = 937.38 mm^2
    result = API520_A_g(P2=800e3, Kd=0.62, Kc=0.9, **AIR)
    assert result == pytest.approx(536.47e-6 * 0.975 / (0.62 * 0.9), rel=2e-4)


def test_subcritical_equation_has_no_Kb():
    # documented sub-critical equation omits Kb, so A stays 536.47 mm^2
    assert API520_A_g(P2=800e3, Kb=0.8, **AIR) == pytest.approx(536.47e-6, rel=2e-4)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_proportional_to_mass_flow(P2):
    args = dict(AIR, m=2.5)
    # A(2.5 kg/s) = 2.5*A(1 kg/s)
    assert API520_A_g(P2=P2, **args) == pytest.approx(2.5 * API520_A_g(P2=P2, **AIR), rel=1e-10)


def test_documented_mass_flux():
    # G = (24270/3600)/3699.05e-6 = 1822.5 kg/(s*m^2)
    assert EXAMPLE["m"] / API520_A_g(**EXAMPLE) == pytest.approx(1822.54, rel=2e-4)


# LOOKS WRONG: Kd is "0.62 when used with a rupture disc"; I would expect 0.975 for a PRV with or without a rupture disk and 0.62 only for sizing a rupture disk with no PRV installed, because API 520 assigns it that way and the combination is handled by Kc.
# LOOKS WRONG: P2 is described as "built-up backpressure"; I would expect total absolute backpressure (atmospheric plus superimposed plus built-up), because the sub-critical equation and the 101325 Pa default need an absolute downstream pressure.
# LOOKS WRONG: the equations are shown with symbols documented in kg/s, Pa and m^2; I would expect them to state kg/h, kPa and mm^2, because 17.9 and C only hold in those units (the Notes mention this separately).
# LOOKS WRONG: C appears in the critical-flow equation but is never defined; I would expect C = 0.03948*sqrt(k*(2/(k+1))^((k+1)/(k-1))), and likewise a definition of F2, because the result cannot be derived without them.
