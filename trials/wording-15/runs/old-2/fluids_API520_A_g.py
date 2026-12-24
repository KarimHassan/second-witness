import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# The documented equations use API 520 SI units: W [kg/h], P [kPa abs], A [mm^2].
# The function takes kg/s and Pa and returns m^2, so:
#   W = m*3600, P_kPa = P_Pa/1000, A_m2 = A_mm2*1e-6
# API 520 definitions of the terms the equations use:
#   C  = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   r  = P2/P1
#   F2 = sqrt((k/(k-1)) * r**(2/k) * (1 - r**((k-1)/k)) / (1 - r))
#   Pcf = P1*(2/(k+1))**(k/(k-1)); flow is critical when P2 < Pcf
# The constants 0.03948 and 17.9 are rounded, hence REL.
REL = 1e-3


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    W = m*3600.0
    A_mm2 = W/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    W = m*3600.0
    P1k, P2k = P1/1000.0, P2/1000.0
    A_mm2 = 17.9*W/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*P1k*(P1k - P2k)))
    return A_mm2*1e-6


EXAMPLE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)


def test_critical_worked_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.0 mm^2
    assert API520_A_g(**EXAMPLE) == pytest.approx(3699.0e-6, rel=REL)


def test_subcritical_worked_example():
    # r = 532/670 = 0.79403, F2 = 0.85477
    # A = 17.9*24270/(0.85477*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    result = API520_A_g(P2=532E3, **EXAMPLE)
    assert result == pytest.approx(4248.3e-6, rel=REL)


def test_mass_flux_example():
    # G = (24270/3600)/3699.0e-6 = 6.74167/3699.0e-6 = 1822.6 kg/(s*m^2)
    flux = (24270/3600.)/API520_A_g(**EXAMPLE)
    assert flux == pytest.approx(1822.6, rel=REL)


@pytest.mark.parametrize("m,T,Z,MW,k,P1", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6),
    (0.05, 250.0, 0.95, 2.016, 1.41, 5.0E6),
    (12.0, 500.0, 0.8, 100.0, 1.05, 2.5E6),
    (3.0, 420.0, 1.02, 4.0, 1.66, 8.0E5),
])
def test_critical_equation_various_gases(m, T, Z, MW, k, P1):
    # A = m*3600/(C*0.975*(P1/1000))*sqrt(T*Z/MW)*1e-6, default P2 is below Pcf
    expected = critical_area(m, T, Z, MW, k, P1)
    assert API520_A_g(m, T, Z, MW, k, P1) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("m,T,Z,MW,k,P1,P2", [
    (1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6, 8.0E5),
    (0.05, 250.0, 0.95, 2.016, 1.41, 5.0E6, 4.5E6),
    (12.0, 500.0, 0.8, 100.0, 1.05, 2.5E6, 2.0E6),
    (3.0, 420.0, 1.02, 4.0, 1.66, 8.0E5, 6.0E5),
])
def test_subcritical_equation_various_gases(m, T, Z, MW, k, P1, P2):
    # A = 17.9*m*3600/(F2*0.975)*sqrt(T*Z/(MW*P1k*(P1k - P2k)))*1e-6
    expected = subcritical_area(m, T, Z, MW, k, P1, P2)
    result = API520_A_g(m, T, Z, MW, k, P1, P2=P2)
    assert result == pytest.approx(expected, rel=REL)


def test_default_backpressure_gives_subcritical_at_low_relieving_pressure():
    # Pcf = 150*(2/2.4)**3.5 = 79.2 kPa < 101.325 kPa, so subcritical
    expected = subcritical_area(1.0, 300.0, 1.0, 28.97, 1.4, 150E3, 101325.0)
    result = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 150E3)
    assert result == pytest.approx(expected, rel=REL)


def test_just_below_critical_pressure_uses_critical_equation():
    # Pcf = 1e6*(2/2.4)**3.5 = 528282 Pa; P2 = 520000 Pa is critical
    expected = critical_area(1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6)
    result = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6, P2=520E3)
    assert result == pytest.approx(expected, rel=REL)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # Pcf = 528282 Pa; P2 = 540000 Pa is subcritical
    expected = subcritical_area(1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6, 540E3)
    result = API520_A_g(1.0, 300.0, 1.0, 28.97, 1.4, 1.0E6, P2=540E3)
    assert result == pytest.approx(expected, rel=REL)


def test_critical_area_independent_of_backpressure():
    # The critical equation has no P2; both 101325 Pa and 300 kPa are below 390 kPa
    low = API520_A_g(**EXAMPLE)
    high = API520_A_g(P2=300E3, **EXAMPLE)
    assert high == pytest.approx(low, rel=1e-12)


@pytest.mark.parametrize("name,value", [("Kd", 0.62), ("Kb", 0.8), ("Kc", 0.9)])
def test_critical_correction_factors_divide_area(name, value):
    # A is proportional to 1/(Kd*Kb*Kc); Kd changes from its default of 0.975
    base = API520_A_g(**EXAMPLE)
    ratio = 0.975/value if name == "Kd" else 1.0/value
    result = API520_A_g(**EXAMPLE, **{name: value})
    assert result == pytest.approx(base*ratio, rel=1e-9)


@pytest.mark.parametrize("name,value", [("Kd", 0.62), ("Kc", 0.9)])
def test_subcritical_correction_factors_divide_area(name, value):
    # A is proportional to 1/(Kd*Kc)
    base = API520_A_g(P2=532E3, **EXAMPLE)
    ratio = 0.975/value if name == "Kd" else 1.0/value
    result = API520_A_g(P2=532E3, **EXAMPLE, **{name: value})
    assert result == pytest.approx(base*ratio, rel=1e-9)


def test_subcritical_area_has_no_Kb():
    # The documented subcritical equation contains only Kd and Kc
    base = API520_A_g(P2=532E3, **EXAMPLE)
    result = API520_A_g(P2=532E3, Kb=0.8, **EXAMPLE)
    assert result == pytest.approx(base, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532E3])
def test_area_proportional_to_mass_flow(P2):
    # Both equations are linear in m, so 3*m gives 3*A
    args = dict(EXAMPLE, P2=P2)
    base = API520_A_g(**args)
    args["m"] *= 3.0
    assert API520_A_g(**args) == pytest.approx(3.0*base, rel=1e-9)


@pytest.mark.parametrize("P2", [101325.0, 532E3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt(T*Z/M): T*4 and M*1 gives factor 2; then M*16 gives factor 2/4 = 0.5
    args = dict(EXAMPLE, P2=P2)
    base = API520_A_g(**args)
    args["T"] *= 4.0
    assert API520_A_g(**args) == pytest.approx(2.0*base, rel=1e-9)
    args["MW"] *= 16.0
    assert API520_A_g(**args) == pytest.approx(0.5*base, rel=1e-9)


# LOOKS WRONG: Kd is 0.62 "when used with a rupture disc", but I would expect 0.975 for a relief valve with or without an upstream disc (with Kc for the combination), because API 520 uses 0.62 for sizing a rupture disk with no relief valve installed.
# LOOKS WRONG: P2 is called the built-up backpressure, "the increase in pressure during flow", but I would expect total absolute backpressure (superimposed plus built-up), because the equation uses P1 - P2 with absolute P1 and the default P2 is atmospheric pressure.
