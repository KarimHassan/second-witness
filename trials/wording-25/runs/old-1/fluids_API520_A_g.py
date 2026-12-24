import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# Common case: API 520 example gas. Flow is 24270 kg/h.
M_DOT = 24270 / 3600.0
T = 348.0
Z = 0.90
MW = 51.0
K = 1.11
P1 = 670e3


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # API 520 SI units: W [kg/h], P1 [kPa], A [mm^2]
    # C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    # A = W/(C*Kd*P1*Kb*Kc)*sqrt(T*Z/M), then mm^2 -> m^2
    C = 0.03948 * np.sqrt(k * (2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0)))
    W = m * 3600.0
    return W / (C * Kd * (P1 / 1000.0) * Kb * Kc) * np.sqrt(T * Z / MW) * 1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # r = P2/P1
    # F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r))
    # A = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2))), P in kPa, then mm^2 -> m^2
    r = P2 / P1
    F2 = np.sqrt(k / (k - 1.0) * r ** (2.0 / k) * (1.0 - r ** ((k - 1.0) / k)) / (1.0 - r))
    W = m * 3600.0
    P1k, P2k = P1 / 1000.0, P2 / 1000.0
    return 17.9 * W / (F2 * Kd * Kc) * np.sqrt(T * Z / (MW * P1k * (P1k - P2k))) * 1e-6


def test_documented_critical_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.02489
    # A = 24270/(0.02489*0.975*670)*sqrt(348*0.9/51) = 3699 mm^2
    res = API520_A_g(m=M_DOT, T=T, Z=Z, MW=MW, k=K, P1=P1, Kb=1, Kc=1)
    assert res == pytest.approx(3699e-6, rel=5e-4)
    assert res == pytest.approx(0.0036990460646834414, rel=1e-6)


def test_documented_subcritical_example():
    # r = 532/670 = 0.7940; F2 = 0.8548
    # A = 17.9*24270/(0.8548*0.975)*sqrt(348*0.9/(51*670*138)) = 4248 mm^2
    res = API520_A_g(m=M_DOT, T=T, Z=Z, MW=MW, k=K, P1=P1, P2=532e3, Kd=0.975, Kb=1, Kc=1)
    assert res == pytest.approx(4248e-6, rel=5e-4)
    assert res == pytest.approx(0.004248358775943481, rel=1e-6)


def test_documented_mass_flux_example():
    # 6.741667 kg/s / 0.003699046 m^2 = 1822.54 kg/(s*m^2)
    res = API520_A_g(m=M_DOT, T=T, Z=Z, MW=MW, k=K, P1=P1)
    assert M_DOT / res == pytest.approx(1822.541960488834, rel=1e-6)


@pytest.mark.parametrize("m,T_,Z_,MW_,k,P1_", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6),
    (0.05, 500.0, 0.8, 2.016, 1.41, 5.0e6),
    (20.0, 250.0, 0.95, 16.04, 1.31, 2.5e6),
    (3.0, 420.0, 0.7, 100.0, 1.05, 8.0e5),
    (2.0, 600.0, 1.0, 4.003, 1.667, 3.0e6),
])
def test_critical_flow_matches_equation(m, T_, Z_, MW_, k, P1_):
    # A = W/(C*Kd*P1)*sqrt(T*Z/M); all cases have P2 = 101.325 kPa below
    # P1*(2/(k+1))**(k/(k-1))
    expected = critical_area(m, T_, Z_, MW_, k, P1_)
    assert API520_A_g(m, T_, Z_, MW_, k, P1_) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("k,P1_,P2_", [
    (1.4, 1.0e6, 7.0e5),
    (1.4, 1.0e6, 9.5e5),
    (1.11, 6.7e5, 4.5e5),
    (1.667, 3.0e6, 2.0e6),
    (1.05, 8.0e5, 6.0e5),
])
def test_subcritical_flow_matches_equation(k, P1_, P2_):
    # A = 17.9*W/(F2*Kd)*sqrt(T*Z/(M*P1*(P1-P2))); all P2 exceed the
    # critical flow pressure P1*(2/(k+1))**(k/(k-1))
    expected = subcritical_area(2.0, 320.0, 0.92, 30.0, k, P1_, P2_)
    res = API520_A_g(2.0, 320.0, 0.92, 30.0, k, P1_, P2=P2_)
    assert res == pytest.approx(expected, rel=1e-3)


def test_default_backpressure_can_give_subcritical_flow():
    # Critical pressure = 150*(2/2.4)**3.5 = 79.2 kPa < 101.325 kPa
    expected = subcritical_area(1.0, 300.0, 1.0, 28.97, 1.4, 150e3, 101325.0)
    res = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 150e3)
    assert res == pytest.approx(expected, rel=1e-3)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical equation; critical pressure = 390 kPa
    a = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=101325)
    b = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=300e3)
    assert a == pytest.approx(b, rel=1e-12)


def test_regimes_nearly_agree_around_critical_pressure():
    # Pcf = 1000*(2/2.4)**3.5 = 528.28 kPa; both equations meet there, within
    # the rounding of 17.9 and 0.03948
    Pcf = 1.0e6 * (2.0 / 2.4) ** 3.5
    below = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, P2=Pcf * 0.999)
    above = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, P2=Pcf * 1.001)
    assert below == pytest.approx(above, rel=3e-3)


@pytest.mark.parametrize("P2_", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2_):
    # A is linear in m: 3*m gives 3*A
    a = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=P2_)
    b = API520_A_g(3 * M_DOT, T, Z, MW, K, P1, P2=P2_)
    assert b == pytest.approx(3 * a, rel=1e-12)


@pytest.mark.parametrize("P2_", [101325.0, 532e3])
def test_area_scales_with_root_TZ_over_M(P2_):
    # sqrt(T*Z/M): T*4 doubles A, M*4 halves A
    a = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=P2_)
    assert API520_A_g(M_DOT, 4 * T, Z, MW, K, P1, P2=P2_) == pytest.approx(2 * a, rel=1e-12)
    assert API520_A_g(M_DOT, T, Z, 4 * MW, K, P1, P2=P2_) == pytest.approx(a / 2, rel=1e-12)


@pytest.mark.parametrize("P2_", [101325.0, 532e3])
def test_area_inverse_in_Kd_and_Kc(P2_):
    # A(Kd=0.62, Kc=0.9) = A(0.975, 1)*0.975/(0.62*0.9)
    a = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=P2_)
    b = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=P2_, Kd=0.62, Kc=0.9)
    assert b == pytest.approx(a * 0.975 / (0.62 * 0.9), rel=1e-12)


def test_critical_area_inverse_in_Kb():
    # Kb is in the denominator: A(Kb=0.8) = A/0.8
    a = API520_A_g(M_DOT, T, Z, MW, K, P1)
    b = API520_A_g(M_DOT, T, Z, MW, K, P1, Kb=0.8)
    assert b == pytest.approx(a / 0.8, rel=1e-12)


def test_subcritical_area_does_not_use_Kb():
    # The documented subcritical equation contains Kd and Kc but no Kb
    a = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=532e3)
    b = API520_A_g(M_DOT, T, Z, MW, K, P1, P2=532e3, Kb=0.8)
    assert b == pytest.approx(a, rel=1e-12)


# LOOKS WRONG: P2 is described as "built-up backpressure; the increase in pressure during flow", I would expect total absolute backpressure (superimposed plus built-up), because the equations use P2/P1 and P1-P2 with absolute P1 and the default P2 is atmospheric.
# LOOKS WRONG: Kd of 0.62 is said to apply "when used with a rupture disc", I would expect 0.975 for a relief valve with a rupture disk (with Kc applied) and 0.62 only for sizing a rupture disk with no relief valve, per API 520 Part 1.
