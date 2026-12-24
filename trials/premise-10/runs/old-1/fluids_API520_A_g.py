import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# API 520 Part 1, SI form: W [kg/h] = 3600*m, P [kPa] = Pa/1000, A [mm^2] = 1e6*A [m^2]
#   C  = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)),  r = P2/P1
#   critical flow when P2 <= P1*(2/(k+1))**(k/(k-1))
# The tolerances allow for the rounding of the constants 0.03948 and 17.9.


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    A_mm2 = m*3600.0/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    A_mm2 = 17.9*m*3600.0/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*(P1/1000.0)*((P1 - P2)/1000.0)))
    return A_mm2*1e-6


BASE = dict(m=24270/3600., T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_api_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.0 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699.0e-6, rel=1e-3)


def test_subcritical_api_example():
    # r = 532/670 = 0.79403, F2 = 0.8548
    # A = 17.9*24270/(0.8548*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    assert API520_A_g(P2=532e3, **BASE) == pytest.approx(4248.3e-6, rel=2e-3)


@pytest.mark.parametrize("m, T, Z, MW, k, P1, P2", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, 101325.0),
    (0.05, 250.0, 0.8, 2.016, 1.41, 5.0e6, 1.0e6),
    (20.0, 500.0, 0.95, 18.02, 1.31, 2.0e6, 5.0e5),
    (3.0, 400.0, 1.05, 100.0, 1.05, 3.0e5, 101325.0),
    (2.0, 320.0, 0.99, 39.95, 1.67, 8.0e5, 2.0e5),
])
def test_critical_equation(m, T, Z, MW, k, P1, P2):
    # A = 3600*m/(C*0.975*P1/1000)*sqrt(T*Z/MW)*1e-6, all P2 below critical
    expected = critical_area(m, T, Z, MW, k, P1)
    assert API520_A_g(m, T, Z, MW, k, P1, P2) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("m, T, Z, MW, k, P1, P2", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0e6, 7.0e5),
    (0.05, 250.0, 0.8, 2.016, 1.41, 5.0e6, 4.5e6),
    (20.0, 500.0, 0.95, 18.02, 1.31, 2.0e6, 1.5e6),
    (3.0, 400.0, 1.05, 100.0, 1.05, 3.0e5, 2.5e5),
    (2.0, 320.0, 0.99, 39.95, 1.67, 8.0e5, 6.0e5),
    (0.5, 290.0, 1.0, 44.0, 1.3, 1.5e5, 101325.0),
])
def test_subcritical_equation(m, T, Z, MW, k, P1, P2):
    # A = 17.9*3600*m/(F2*0.975)*sqrt(T*Z/(MW*P1*(P1-P2)))*1e-6, P in kPa
    expected = subcritical_area(m, T, Z, MW, k, P1, P2)
    assert API520_A_g(m, T, Z, MW, k, P1, P2) == pytest.approx(expected, rel=2e-3)


def test_default_backpressure_is_atmospheric():
    # P2 = 101325 Pa is below the critical pressure of about 390 kPa
    assert API520_A_g(**BASE) == pytest.approx(API520_A_g(P2=101325.0, **BASE), rel=1e-12)


def test_critical_area_independent_of_backpressure():
    # P2 does not appear in the critical equation
    assert API520_A_g(P2=3.0e5, **BASE) == pytest.approx(API520_A_g(P2=1.0e5, **BASE), rel=1e-12)


def test_just_below_critical_pressure_uses_critical_equation():
    # Pcf = 670*(2/2.11)**(1.11/0.11) = 390.4 kPa; P2 = 385 kPa is critical
    expected = critical_area(**BASE)  # 3699.0 mm^2
    assert API520_A_g(P2=385e3, **BASE) == pytest.approx(expected, rel=1e-3)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # P2 = 396 kPa exceeds Pcf = 390.4 kPa
    expected = subcritical_area(P2=396e3, **BASE)
    assert API520_A_g(P2=396e3, **BASE) == pytest.approx(expected, rel=2e-3)


def test_critical_correction_factors():
    # A = 3699.0 mm^2 * 0.975/(0.62*0.8*0.9)
    expected = critical_area(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=1e-3)


def test_subcritical_correction_factors():
    # A = 4248.3 mm^2 * 0.975/(0.62*0.9)
    expected = subcritical_area(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    result = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(expected, rel=2e-3)


def test_subcritical_does_not_use_Kb():
    # the documented subcritical equation contains no Kb
    assert API520_A_g(P2=532e3, Kb=0.8, **BASE) == pytest.approx(
        API520_A_g(P2=532e3, Kb=1.0, **BASE), rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    # both equations are linear in m, so doubling m gives 2*A
    args = dict(BASE, P2=P2)
    doubled = dict(args, m=2*args["m"])
    assert API520_A_g(**doubled) == pytest.approx(2*API520_A_g(**args), rel=1e-12)


def test_mass_flux_example():
    # (24270/3600)/3699.0e-6 = 6.74167/3699.0e-6 = 1822.6 kg/(s*m^2)
    assert BASE["m"]/API520_A_g(**BASE) == pytest.approx(1822.6, rel=1e-3)


# LOOKS WRONG: P2 is described as the "built-up backpressure; the increase in pressure during flow", I would expect total absolute backpressure (atmospheric plus superimposed plus built-up), because the equations use P1-P2 with absolute P1 and the default is 101325 Pa.
# LOOKS WRONG: Kd = 0.62 is stated for use "with a rupture disc", I would expect it for sizing a rupture disk without a relief valve, because API 520 keeps Kd = 0.975 with Kc for a disk upstream of a PRV.
