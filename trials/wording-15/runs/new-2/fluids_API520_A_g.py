import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


def coefficient_C(k):
    # API 520 Part 1, SI units: C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    return 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))


def coefficient_F2(k, r):
    # API 520 Part 1: F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)), r = P2/P1
    return np.sqrt(k / (k - 1.0) * r ** (2.0 / k) * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # A[mm^2] = W[kg/h]/(C*Kd*P1[kPa]*Kb*Kc)*sqrt(T*Z/M), returned in m^2
    W = m * 3600.0
    return W / (coefficient_C(k) * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW) * 1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # A[mm^2] = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2))), W in kg/h, P in kPa
    W = m * 3600.0
    P1k, P2k = P1 / 1000.0, P2 / 1000.0
    F2 = coefficient_F2(k, P2 / P1)
    return 17.9 * W / (F2 * Kd * Kc) * np.sqrt(T * Z / (MW * P1k * (P1k - P2k))) * 1e-6


BASE = dict(m=24270 / 3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_api_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.1 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699.1e-6, rel=2e-4)


def test_subcritical_api_example():
    # r = 532/670 = 0.79403; F2 = 0.85477
    # A = 17.9*24270/(0.85477*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **BASE) == pytest.approx(4248.3e-6, rel=2e-4)


def test_critical_air():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300*1/28.97) = 439.5 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=28.97, k=1.4, P1=1e6)
    assert result == pytest.approx(439.5e-6, rel=5e-4)


@pytest.mark.parametrize("k", [1.05, 1.2, 1.4, 1.67])
def test_critical_various_k(k):
    args = dict(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=2e6)
    # A = 9000/(C(k)*0.975*2000)*sqrt(400*0.95/44) * 1e-6
    expected = critical_area(**args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("P2", [450e3, 550e3, 600e3, 650e3])
def test_subcritical_various_backpressure(P2):
    # critical flow pressure = 670*(2/2.11)**(1.11/0.11) = 390.3 kPa, so all are sub-critical
    # A = 17.9*24270/(F2*0.975)*sqrt(348*0.9/(51*670*(670-P2/1000))) * 1e-6
    expected = subcritical_area(P2=P2, **BASE)
    assert API520_A_g(P2=P2, **BASE) == pytest.approx(expected, rel=1e-5)


def test_default_backpressure_can_give_subcritical_flow():
    args = dict(m=0.5, T=300.0, Z=1.0, MW=28.97, k=1.4, P1=150e3)
    # critical flow pressure = 150*0.52828 = 79.2 kPa < 101.325 kPa, so sub-critical
    # A = 17.9*1800/(F2*0.975)*sqrt(300/(28.97*150*(150-101.325))) * 1e-6
    expected = subcritical_area(P2=101325.0, **args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=1e-5)


def test_critical_area_independent_of_backpressure():
    # both backpressures are below 390.3 kPa, so A = 3699.1 mm^2 for each
    low = API520_A_g(P2=101325.0, **BASE)
    high = API520_A_g(P2=350e3, **BASE)
    assert high == pytest.approx(low, rel=1e-12)


def test_critical_correction_factors():
    # A = critical area/(Kb*Kc) with Kd = 0.8: 3699.1*0.975/(0.8*0.85*0.9) = 5893 mm^2
    expected = critical_area(Kd=0.8, Kb=0.85, Kc=0.9, **BASE)
    result = API520_A_g(Kd=0.8, Kb=0.85, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=1e-5)


def test_subcritical_correction_factors():
    # 4248.3*0.975/(0.8*0.9) = 5753 mm^2
    expected = subcritical_area(P2=532e3, Kd=0.8, Kc=0.9, **BASE)
    result = API520_A_g(P2=532e3, Kd=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=1e-5)


def test_subcritical_does_not_use_Kb():
    # the sub-critical equation has no Kb term, so A stays 4248.3 mm^2
    result = API520_A_g(P2=532e3, Kb=0.8, **BASE)
    assert result == pytest.approx(subcritical_area(P2=532e3, **BASE), rel=1e-5)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    args = dict(BASE, P2=P2)
    single = API520_A_g(**args)
    args["m"] = 2.0 * BASE["m"]
    # A is linear in m: ratio = 2
    assert API520_A_g(**args) == pytest.approx(2.0 * single, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    single = API520_A_g(P2=P2, **BASE)
    args = dict(BASE, T=2 * BASE["T"], MW=BASE["MW"] / 2)
    # sqrt(2T*Z/(M/2)) = 2*sqrt(T*Z/M)
    assert API520_A_g(P2=P2, **args) == pytest.approx(2.0 * single, rel=1e-12)


# LOOKS WRONG: Kd is said to be 0.62 "when used with a rupture disc"; expected 0.975 for a relief valve with or without an upstream disc (with Kc for the combination) and 0.62 only for sizing a rupture disk without a relief valve, otherwise the area is heavily oversized and the disc is penalised twice.
# LOOKS WRONG: P2 is defined as the built-up backpressure, the increase in outlet pressure during flow; expected the total absolute backpressure (atmospheric plus superimposed plus built-up), as the 101325 Pa default and the P1-P2 term require.

# WORDING: "interlally" should be "internally".
# WORDING: C and F2 appear in the equations without definitions; give their formulas in terms of k and P2/P1, with the critical-flow criterion.
