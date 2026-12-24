import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # API 520 SI units: W [kg/h], P [kPa], A [mm^2]
    # C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    W = m * 3600.0
    C = 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    A_mm2 = W / (C * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW)
    return A_mm2 * 1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k)) / (1 - r)), r = P2/P1
    W = m * 3600.0
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k)
                 * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    P1k, P2k = P1 / 1000.0, P2 / 1000.0
    A_mm2 = 17.9 * W / (F2 * Kd * Kc) * np.sqrt(T * Z / (MW * P1k * (P1k - P2k)))
    return A_mm2 * 1e-6


EXAMPLE = dict(m=24270 / 3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)
AIR = dict(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4)


def test_documented_critical_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270*sqrt(348*0.9/51)/(0.024890*0.975*670) = 3699.0 mm^2
    assert API520_A_g(**EXAMPLE) == pytest.approx(3699.0e-6, rel=5e-4)


def test_documented_subcritical_example():
    # r = 532/670 = 0.79403, above critical ratio 0.58259; F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(313.2/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **EXAMPLE) == pytest.approx(4248.3e-6, rel=5e-4)


def test_air_critical_hand_value():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600*sqrt(300/29)/(0.027033*0.975*1000) = 439.30 mm^2
    assert API520_A_g(P1=1e6, **AIR) == pytest.approx(439.30e-6, rel=5e-4)


def test_air_subcritical_hand_value():
    # r = 0.75; F2 = sqrt(3.5*0.663004*0.078907/0.25) = 0.855815
    # A = 17.9*3600/(0.855815*0.975)*sqrt(300/(29*200*50)) = 2483.9 mm^2
    result = API520_A_g(P1=200e3, P2=150e3, **AIR)
    assert result == pytest.approx(2483.9e-6, rel=5e-4)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
def test_critical_equation_over_k(k):
    args = dict(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=2e6)
    # A = W/(C*Kd*P1*Kb*Kc)*sqrt(T*Z/M)
    assert API520_A_g(**args) == pytest.approx(critical_area(**args), rel=1e-4)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("ratio", [0.7, 0.85, 0.95])
def test_subcritical_equation_over_k_and_pressure_ratio(k, ratio):
    args = dict(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=2e6, P2=ratio * 2e6)
    # A = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2)))
    assert API520_A_g(**args) == pytest.approx(subcritical_area(**args), rel=1e-4)


def test_backpressure_just_below_critical_ratio_uses_critical_equation():
    # critical pressure = 1000*(2/2.4)**3.5 = 528.28 kPa; P2 = 500 kPa is below
    result = API520_A_g(P1=1e6, P2=500e3, **AIR)
    assert result == pytest.approx(critical_area(P1=1e6, **AIR), rel=1e-4)


def test_backpressure_just_above_critical_ratio_uses_subcritical_equation():
    # P2 = 560 kPa is above the critical pressure of 528.28 kPa
    result = API520_A_g(P1=1e6, P2=560e3, **AIR)
    expected = subcritical_area(P1=1e6, P2=560e3, **AIR)
    assert result == pytest.approx(expected, rel=1e-4)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical flow equation
    low = API520_A_g(P1=1e6, P2=101325.0, **AIR)
    high = API520_A_g(P1=1e6, P2=400e3, **AIR)
    assert high == pytest.approx(low, rel=1e-12)


def test_critical_correction_factors_divide_area():
    result = API520_A_g(P1=1e6, Kd=0.8, Kb=0.85, Kc=0.9, **AIR)
    # A = 439.30e-6*0.975/(0.8*0.85*0.9) = 699.83e-6 m^2
    assert result == pytest.approx(699.83e-6, rel=5e-4)


def test_subcritical_kd_and_kc_divide_area():
    result = API520_A_g(P1=200e3, P2=150e3, Kd=0.8, Kc=0.9, **AIR)
    # A = 2483.9e-6*0.975/(0.8*0.9) = 3363.6e-6 m^2
    assert result == pytest.approx(3363.6e-6, rel=5e-4)


def test_subcritical_area_does_not_use_kb():
    # Kb does not appear in the subcritical equation
    base = API520_A_g(P1=200e3, P2=150e3, **AIR)
    changed = API520_A_g(P1=200e3, P2=150e3, Kb=0.8, **AIR)
    assert changed == pytest.approx(base, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_proportional_to_mass_flow(P2):
    args = dict(T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=P2)
    # both equations are linear in m, so 3 kg/s needs 3 times the 1 kg/s area
    one = API520_A_g(m=1.0, **args)
    three = API520_A_g(m=3.0, **args)
    assert three == pytest.approx(3.0 * one, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 800e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    base = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=P2)
    changed = API520_A_g(m=1.0, T=600.0, Z=0.8, MW=58.0, k=1.4, P1=1e6, P2=P2)
    # sqrt((600/300)*(0.8/1.0)/(58/29)) = sqrt(0.8) = 0.894427
    assert changed == pytest.approx(base * np.sqrt(0.8), rel=1e-12)


# LOOKS WRONG: P2 is described as "built-up backpressure; the increase in pressure during flow", I would expect total absolute backpressure (superimposed plus built-up, including atmospheric), because the equation uses P1-P2 with absolute P1 and the default P2 is 101325 Pa.
# LOOKS WRONG: Kd is given as 0.62 "when used with a rupture disc", I would expect 0.62 only for sizing a rupture disk without a PRV, because API 520 uses 0.975 with Kc for a PRV combined with a rupture disk.
