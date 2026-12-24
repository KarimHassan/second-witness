import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


def critical_pressure_ratio(k):
    # Pcf/P1 = (2/(k+1))**(k/(k-1)), API 520 Part 1
    return (2.0/(k + 1.0))**(k/(k - 1.0))


def expected_critical(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))  (API 520 SI form)
    # A [mm^2] = W [kg/h] / (C*Kd*P1 [kPa]*Kb*Kc) * sqrt(T*Z/M)
    # A [m^2] = A [mm^2] * 1e-6
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    return (m*3600.0)/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)*1e-6


def expected_subcritical(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    # r = P2/P1
    # F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r))
    # A [mm^2] = 17.9*W/(F2*Kd*Kc) * sqrt(T*Z/(M*P1*(P1-P2))), W in kg/h, P in kPa
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    P1k, P2k = P1/1000.0, P2/1000.0
    return 17.9*(m*3600.0)/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*P1k*(P1k - P2k)))*1e-6


BASE = dict(m=24270/3600.0, T=348.0, Z=0.90, MW=51.0, k=1.11, P1=670e3)


def test_critical_worked_example_by_hand():
    # C = 0.03948*sqrt(1.11*(2/2.11)**19.1818) = 0.03948*0.63045 = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51)
    #   = 1492.7*2.4781 = 3699 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699e-6, rel=1e-3)


def test_subcritical_worked_example_by_hand():
    # r = 532/670 = 0.79403, F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.9/(51*670*138))
    #   = 521274*0.0081498 = 4248 mm^2
    assert API520_A_g(P2=532e3, **BASE) == pytest.approx(4248e-6, rel=1e-3)


def test_docstring_mass_flux():
    # G = m/A = 6.74167/0.003699 = 1822.5 kg/(s*m^2)
    G = BASE["m"]/API520_A_g(**BASE)
    assert G == pytest.approx(1822.5, rel=1e-3)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
def test_critical_flow_various_k(k):
    args = dict(m=2.0, T=400.0, Z=0.95, MW=29.0, k=k, P1=1.5e6)
    # P2/P1 = 101325/1.5e6 = 0.068, below every critical ratio here
    assert 101325/1.5e6 < critical_pressure_ratio(k)
    # arithmetic as in expected_critical
    assert API520_A_g(**args) == pytest.approx(expected_critical(**args), rel=1e-3)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("r", [0.7, 0.8, 0.95])
def test_subcritical_flow_various_k_and_backpressure(k, r):
    args = dict(m=2.0, T=400.0, Z=0.95, MW=29.0, k=k, P1=1.5e6, P2=r*1.5e6)
    assert r > critical_pressure_ratio(k)
    # arithmetic as in expected_subcritical
    assert API520_A_g(**args) == pytest.approx(expected_subcritical(**args), rel=1e-3)


def test_default_backpressure_gives_subcritical_at_low_upstream_pressure():
    args = dict(m=1.0, T=300.0, Z=1.0, MW=44.0, k=1.11, P1=150e3)
    # r = 101325/150000 = 0.6755 > (2/2.11)**10.0909 = 0.5826
    expected = expected_subcritical(P2=101325.0, **args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("r", [0.1, 0.3, 0.5, 0.57])
def test_critical_area_independent_of_backpressure(r):
    # r < 0.5826, so A = 3699 mm^2 as in the critical worked example
    A = API520_A_g(P2=r*670e3, **BASE)
    assert A == pytest.approx(expected_critical(**BASE), rel=1e-3)


def test_just_on_subcritical_side():
    # r = 0.60 > 0.5826
    expected = expected_subcritical(P2=0.60*670e3, **BASE)
    assert API520_A_g(P2=0.60*670e3, **BASE) == pytest.approx(expected, rel=1e-3)


def test_critical_correction_factors():
    # A = 3699 mm^2 * 0.975/(0.62*0.8*0.9)
    #   = 3699*2.18414 = 8079 mm^2
    A = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert A == pytest.approx(8079e-6, rel=1e-3)


def test_subcritical_correction_factors():
    # A = 4248 mm^2 * 0.975/(0.62*0.9)
    #   = 4248*1.74731 = 7423 mm^2
    A = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    assert A == pytest.approx(7423e-6, rel=1e-3)


def test_subcritical_equation_has_no_Kb():
    # documented sub-critical equation contains no Kb: A stays 4248 mm^2
    A = API520_A_g(P2=532e3, Kb=0.8, **BASE)
    assert A == pytest.approx(4248e-6, rel=1e-3)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    # both equations are linear in m: A(3m) = 3*A(m)
    args = dict(BASE, P2=P2)
    A1 = API520_A_g(**args)
    args["m"] = 3.0*BASE["m"]
    assert API520_A_g(**args) == pytest.approx(3.0*A1, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # sqrt((4T)*Z/M) = 2*sqrt(T*Z/M)
    args = dict(BASE, P2=P2)
    A1 = API520_A_g(**args)
    args["T"] = 4.0*BASE["T"]
    assert API520_A_g(**args) == pytest.approx(2.0*A1, rel=1e-10)


# LOOKS WRONG: P2 is described as "built-up backpressure; the increase in pressure during flow", but the equations and the 101325 Pa default need the total absolute backpressure (superimposed plus built-up, plus atmospheric), and passing only the increase would undersize sub-critical cases.
# LOOKS WRONG: Kd = 0.62 is said to apply "when used with a rupture disc", but API 520 uses 0.975 for a PRV with or without a rupture disk (with Kc for the combination) and 0.62 for sizing a rupture disk with no PRV installed.
# LOOKS WRONG: the sub-critical F2 equation is presented for any valve, but API 520 applies it to conventional and pilot-operated valves, while balanced bellows valves in sub-critical flow are sized with the critical-flow equation and Kb.
