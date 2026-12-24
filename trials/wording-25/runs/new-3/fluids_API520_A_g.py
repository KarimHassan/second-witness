import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


def C_api(k):
    # API 520 Part 1, SI units (kg/h, kPa, mm^2, K, g/mol):
    # C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    return 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))


def F2_api(k, r):
    # API 520 Part 1, r = P2/P1:
    # F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r))
    return np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    W = m*3600.0      # kg/s -> kg/h
    P1_kPa = P1/1000.0
    A_mm2 = W/(C_api(k)*Kd*P1_kPa*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6  # mm^2 -> m^2


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    W = m*3600.0
    P1_kPa, P2_kPa = P1/1000.0, P2/1000.0
    A_mm2 = (17.9*W/(F2_api(k, P2/P1)*Kd*Kc)
             * np.sqrt(T*Z/(MW*P1_kPa*(P1_kPa - P2_kPa))))
    return A_mm2*1e-6


BASE = dict(m=24270/3600., T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_worked_example_by_hand():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # sqrt(348*0.90/51) = 2.47814
    # A = 24270*2.47814/(0.024890*0.975*670) = 3699.0 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699.0e-6, rel=1e-3)


def test_subcritical_worked_example_by_hand():
    # r = 532/670 = 0.79403; F2 = 0.85478
    # sqrt(348*0.90/(51*670*138)) = 0.0081498
    # A = 17.9*24270*0.0081498/(0.85478*0.975) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **BASE) == pytest.approx(4248.3e-6, rel=1e-3)


def test_documented_critical_example_value():
    # value printed in the docstring, agrees with the 3699.0 mm^2 hand result
    assert API520_A_g(**BASE) == pytest.approx(0.0036990460646834414, rel=1e-6)


def test_documented_subcritical_example_value():
    # value printed in the docstring, agrees with the 4248.3 mm^2 hand result
    result = API520_A_g(P2=532e3, **BASE)
    assert result == pytest.approx(0.004248358775943481, rel=1e-6)


def test_documented_mass_flux():
    # 6.741667 kg/s / 0.003699046 m^2 = 1822.54 kg/(s*m^2)
    flux = BASE['m']/API520_A_g(**BASE)
    assert flux == pytest.approx(1822.541960488834, rel=1e-6)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("P1", [3e5, 1e6, 1e7])
def test_critical_equation_at_default_backpressure(k, P1):
    # A = W/(C*0.975*P1*1*1)*sqrt(320*0.95/29), P2 = 101.325 kPa is critical
    # here because P2/P1 <= 0.338 < 0.487 (lowest critical ratio, k=1.67)
    expected = critical_area(2.0, 320.0, 0.95, 29.0, k, P1)
    result = API520_A_g(m=2.0, T=320.0, Z=0.95, MW=29.0, k=k, P1=P1)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("r", [0.65, 0.8, 0.95])
def test_subcritical_equation(k, r):
    # A = 17.9*W/(F2*0.975*1)*sqrt(320*0.95/(29*1000*1000*(1-r)))
    # all r exceed the highest critical ratio here (0.596 at k=1.05)
    P1 = 1e6
    expected = subcritical_area(2.0, 320.0, 0.95, 29.0, k, P1, r*P1)
    result = API520_A_g(m=2.0, T=320.0, Z=0.95, MW=29.0, k=k, P1=P1, P2=r*P1)
    assert result == pytest.approx(expected, rel=2e-3)


def test_critical_area_independent_of_backpressure():
    # critical pressure = 670*(2/2.11)**(1.11/0.11) = 390.3 kPa;
    # 101.325, 200 and 370 kPa are all below it, and the critical
    # equation has no P2, so each gives 3699.0 mm^2
    for P2 in [101325.0, 200e3, 370e3]:
        assert API520_A_g(P2=P2, **BASE) == pytest.approx(3699.0e-6, rel=1e-3)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # 410 kPa > 390.3 kPa critical pressure, so the subcritical form applies
    expected = subcritical_area(P2=410e3, **BASE)
    assert API520_A_g(P2=410e3, **BASE) == pytest.approx(expected, rel=2e-3)


def test_critical_correction_factors():
    # A = 3699.0*0.975/(0.62*0.8*0.9) = 8079.0 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(3699.0e-6*0.975/(0.62*0.8*0.9), rel=1e-3)


def test_subcritical_Kd_and_Kc():
    # A = 4248.3*0.975/(0.62*0.9) = 7423.2 mm^2
    result = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(4248.3e-6*0.975/(0.62*0.9), rel=1e-3)


def test_subcritical_has_no_Kb():
    # Kb does not appear in the subcritical equation: A stays 4248.3 mm^2
    result = API520_A_g(P2=532e3, Kb=0.8, **BASE)
    assert result == pytest.approx(4248.3e-6, rel=1e-3)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    # both equations are linear in m: A(3m) = 3*A(m)
    args = dict(BASE, P2=P2)
    single = API520_A_g(**args)
    args['m'] = 3.0*BASE['m']
    assert API520_A_g(**args) == pytest.approx(3.0*single, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((2T)*(Z)/(M/2)) = 2*sqrt(T*Z/M)
    args = dict(BASE, P2=P2)
    single = API520_A_g(**args)
    args['T'] = 2.0*BASE['T']
    args['MW'] = BASE['MW']/2.0
    assert API520_A_g(**args) == pytest.approx(2.0*single, rel=1e-10)

# LOOKS WRONG: P2 is described as "built-up backpressure, the increase in pressure during flow", expected total absolute backpressure (atmospheric plus superimposed plus built-up), as the 101325 Pa default and the 532E3 example imply.
# LOOKS WRONG: Kd of 0.62 is given for use "with a rupture disc", expected it for sizing a rupture disk with no relief valve installed, since API 520 treats a valve with an upstream disk using the valve's Kd and Kc.
# LOOKS WRONG: C and F2 appear in the equations but are never defined, expected their API 520 expressions in k and P2/P1, without which the dependence on k is not stated.
# LOOKS WRONG: no criterion separates critical from sub-critical flow, expected critical when P2 <= P1*(2/(k+1))^(k/(k-1)).
# WORDING: "Units are interlally", and it should be "Units are internally".
