import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# The documented equations use W [kg/h], P [kPa abs], A [mm^2] (see Notes).
# C is the API 520 SI gas coefficient:
#     C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
# F2 is the API 520 sub-critical flow coefficient, with r = P2/P1:
#     F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r))
# Critical flow applies when P2 <= P1*(2/(k+1))**(k/(k-1)).
# The published constants are rounded, so a relative tolerance of 1e-3 is used.
RTOL = 1e-3


def C_api(k):
    return 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))


def F2_api(k, r):
    return np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    A_mm2 = m*3600.0/(C_api(k)*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    P1k, P2k = P1/1000.0, P2/1000.0
    A_mm2 = (17.9*m*3600.0/(F2_api(k, P2/P1)*Kd*Kc)
             * np.sqrt(T*Z/(MW*P1k*(P1k - P2k))))
    return A_mm2*1e-6


def critical_pressure(k, P1):
    return P1*(2.0/(k + 1.0))**(k/(k - 1.0))


BASE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)


def test_critical_documented_case():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51)
    #   = 1492.6*2.4781 = 3699 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699e-6, rel=RTOL)


def test_subcritical_documented_case():
    # r = 532/670 = 0.79403, F2 = 0.8548
    # A = 17.9*24270/(0.8548*0.975)*sqrt(348*0.9/(51*670*138))
    #   = 521270*0.0081498 = 4248 mm^2
    assert API520_A_g(P2=532E3, **BASE) == pytest.approx(4248e-6, rel=RTOL)


def test_critical_diatomic_gas():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300*1/29)
    #   = 136.59*3.2163 = 439.3 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6)
    assert result == pytest.approx(439.3e-6, rel=RTOL)


def test_subcritical_diatomic_gas():
    # r = 0.8, F2 = sqrt(3.5*0.72704*0.061766/0.2) = 0.88649
    # A = 17.9*3600/(0.88649*0.975)*sqrt(300/(29*1000*200))
    #   = 74555*0.0071920 = 536.2 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6, P2=8e5)
    assert result == pytest.approx(536.2e-6, rel=RTOL)


@pytest.mark.parametrize("m,T,Z,MW,k,P1", [
    (0.05, 250.0, 0.95, 2.016, 1.41, 5e6),
    (3.0, 450.0, 1.0, 18.02, 1.31, 1.5e6),
    (20.0, 320.0, 0.8, 44.1, 1.13, 2e6),
    (2.0, 300.0, 1.0, 4.0, 1.67, 8e5),
])
def test_critical_various_gases(m, T, Z, MW, k, P1):
    # A = m*3600/(C*0.975*P1/1000)*sqrt(T*Z/MW)*1e-6, default P2 is atmospheric
    expected = critical_area(m, T, Z, MW, k, P1)
    assert API520_A_g(m, T, Z, MW, k, P1) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("k,ratio", [
    (1.05, 0.7), (1.11, 0.9), (1.3, 0.6), (1.4, 0.98), (1.67, 0.75),
])
def test_subcritical_various_ratios(k, ratio):
    # A = 17.9*m*3600/(F2*0.975)*sqrt(T*Z/(MW*P1*(P1-P2)))*1e-6, P in kPa
    P1 = 9e5
    P2 = ratio*P1
    expected = subcritical_area(2.0, 330.0, 0.92, 30.0, k, P1, P2)
    result = API520_A_g(2.0, 330.0, 0.92, 30.0, k, P1, P2=P2)
    assert result == pytest.approx(expected, rel=RTOL)


def test_default_backpressure_is_atmospheric_and_can_be_subcritical():
    # P1 = 150 kPa, k = 1.4: critical pressure = 150*0.52828 = 79.2 kPa
    # P2 = 101.325 kPa exceeds it, so the sub-critical equation applies
    expected = subcritical_area(1.0, 300.0, 1.0, 29.0, 1.4, 150e3, 101325.0)
    result = API520_A_g(1.0, 300.0, 1.0, 29.0, 1.4, 150e3)
    assert result == pytest.approx(expected, rel=RTOL)


def test_critical_area_independent_of_backpressure():
    # Critical pressure = 390 kPa; the critical equation does not contain P2
    low = API520_A_g(P2=101325.0, **BASE)
    high = API520_A_g(P2=350e3, **BASE)
    assert high == pytest.approx(low, rel=1e-12)


@pytest.mark.parametrize("factor", [0.999, 1.001])
def test_each_side_of_critical_pressure(factor):
    # Pcf = 670*(2/2.11)**(1.11/0.11) = 390.3 kPa
    P2 = factor*critical_pressure(1.11, 670e3)
    if factor < 1:
        expected = critical_area(**BASE)
    else:
        expected = subcritical_area(P2=P2, **BASE)
    assert API520_A_g(P2=P2, **BASE) == pytest.approx(expected, rel=RTOL)


def test_area_proportional_to_mass_flow():
    # Both equations are linear in m, so doubling m doubles A
    args = dict(BASE)
    args["m"] = 2*BASE["m"]
    for P2 in (101325.0, 532e3):
        assert API520_A_g(P2=P2, **args) == pytest.approx(
            2*API520_A_g(P2=P2, **BASE), rel=1e-12)


def test_critical_correction_factors():
    # A is proportional to 1/(Kd*Kb*Kc):
    # 3699*0.975/(0.62*0.8*0.9) = 3699*2.1841 = 8079 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(3699e-6*0.975/(0.62*0.8*0.9), rel=RTOL)


def test_subcritical_correction_factors():
    # A is proportional to 1/(Kd*Kc):
    # 4248*0.975/(0.62*0.9) = 4248*1.7473 = 7423 mm^2
    result = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(4248e-6*0.975/(0.62*0.9), rel=RTOL)


def test_subcritical_does_not_use_Kb():
    # The documented sub-critical equation has no Kb term: A stays 4248 mm^2
    result = API520_A_g(P2=532e3, Kb=0.8, **BASE)
    assert result == pytest.approx(4248e-6, rel=RTOL)

# LOOKS WRONG: Kd is 0.62 "when used with a rupture disc", I would expect 0.975 for a PRV with a rupture disk (with Kc applied) and 0.62 only for sizing a rupture disk without a PRV, because API 520 defines it that way.
# LOOKS WRONG: P2 is described as "built-up backpressure", the increase in outlet pressure, I would expect total absolute backpressure (atmospheric plus superimposed plus built-up), because the equation uses P1-P2 with absolute P1 and the default is 101325 Pa.
