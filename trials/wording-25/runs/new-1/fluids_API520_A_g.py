import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


BASE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670e3)


def critical_pressure(P1, k):
    # API 520: Pcf = P1*(2/(k+1))**(k/(k-1))
    return P1*(2.0/(k + 1.0))**(k/(k - 1.0))


def expected_critical(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    # API 520 SI: C = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    # W in kg/h, P1 in kPa, area in mm^2, then converted to m^2
    A_mm2 = m*3600.0/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def expected_subcritical(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2/P1
    # API 520: F2 = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r))
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    P1k, P2k = P1/1000.0, P2/1000.0
    A_mm2 = 17.9*m*3600.0/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*P1k*(P1k - P2k)))
    return A_mm2*1e-6


def test_critical_worked_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.0 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699.0e-6, rel=2e-4)


def test_subcritical_worked_example():
    # r = 532/670 = 0.794030, F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    result = API520_A_g(P2=532e3, **BASE)
    assert result == pytest.approx(4248.3e-6, rel=2e-4)


def test_critical_diatomic_hand_value():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300*1/29) = 439.30 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=29.0, k=1.4, P1=1e6)
    assert result == pytest.approx(439.30e-6, rel=2e-4)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
def test_critical_flow_various_k(k):
    args = dict(m=2.5, T=400.0, Z=0.95, MW=44.0, k=k, P1=2e6)
    # expected = equation for critical flow with default P2 = 101325 Pa
    assert API520_A_g(**args) == pytest.approx(expected_critical(**args), rel=2e-4)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.67])
@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_subcritical_flow_various_k_and_backpressure(k, fraction):
    P1 = 800e3
    Pcf = critical_pressure(P1, k)
    # backpressure placed between the critical pressure and P1
    P2 = Pcf + fraction*(P1 - Pcf)
    args = dict(m=3.0, T=320.0, Z=0.92, MW=30.0, k=k, P1=P1, P2=P2)
    assert API520_A_g(**args) == pytest.approx(expected_subcritical(**args), rel=2e-4)


@pytest.mark.parametrize("fraction", [0.5, 0.99])
def test_backpressure_below_critical_uses_critical_equation(fraction):
    P2 = fraction*critical_pressure(BASE["P1"], BASE["k"])
    result = API520_A_g(P2=P2, **BASE)
    # critical equation does not contain P2
    assert result == pytest.approx(expected_critical(**BASE), rel=2e-4)


def test_default_backpressure_is_atmospheric():
    assert API520_A_g(**BASE) == pytest.approx(API520_A_g(P2=101325.0, **BASE), rel=1e-12)


def test_critical_correction_factors():
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    # expected = 3699.0 mm^2 * 0.975/(0.62*0.8*0.9) = 8079.6 mm^2
    assert result == pytest.approx(8079.6e-6, rel=2e-4)


def test_subcritical_correction_factors():
    result = API520_A_g(P2=532e3, Kd=0.62, Kc=0.9, **BASE)
    # expected = 4248.3 mm^2 * 0.975/(0.62*0.9) = 7423.1 mm^2
    assert result == pytest.approx(7423.1e-6, rel=2e-4)


def test_subcritical_does_not_use_Kb():
    # the documented subcritical equation has no Kb term
    with_Kb = API520_A_g(P2=532e3, Kb=0.7, **BASE)
    without_Kb = API520_A_g(P2=532e3, **BASE)
    assert with_Kb == pytest.approx(without_Kb, rel=1e-12)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_proportional_to_mass_flow(P2):
    args = dict(BASE, P2=P2)
    single = API520_A_g(**args)
    args["m"] = 3.0*args["m"]
    # A is linear in m in both equations
    assert API520_A_g(**args) == pytest.approx(3.0*single, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 532e3])
def test_area_scales_with_sqrt_TZ_over_MW(P2):
    args = dict(BASE, P2=P2)
    original = API520_A_g(**args)
    args.update(T=2.0*args["T"], Z=0.5*args["Z"], MW=4.0*args["MW"])
    # sqrt(2*0.5/4) = 0.5
    assert API520_A_g(**args) == pytest.approx(0.5*original, rel=1e-10)


# LOOKS WRONG: Kd is "0.62 when used with a rupture disc", but I expect 0.975 for a PRV with or without an upstream disk (Kc covers the combination) and 0.62 only for sizing a rupture disk with no PRV, per API 520.
# LOOKS WRONG: P2 is defined as the "built-up backpressure", but I expect total absolute backpressure (superimposed plus built-up), since both set the outlet pressure and the default is atmospheric.
# LOOKS WRONG: C and F2 appear in the equations but are never defined, so the stated method shows no dependence on k or P2/P1 through them; I expect both formulas to be given.
# LOOKS WRONG: no criterion separates critical from sub-critical flow, but I expect P2 compared with Pcf = P1*(2/(k+1))^(k/(k-1)) to be stated.

# WORDING: "interlally" should be "internally".
