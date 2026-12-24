import numpy as np
import pytest

from fluids.safety_valve import API520_A_g


# Definitions from API 520 Part 1 (SI units: W in kg/h, P in kPa, A in mm^2)
#   C   = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   Pcf = P1*(2/(k+1))**(k/(k-1))
#   r   = P2/P1
#   F2  = sqrt((k/(k-1))*r**(2/k)*(1 - r**((k-1)/k))/(1 - r))
# Flow is critical when P2 <= Pcf, otherwise sub-critical.


def critical_area(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    W = m*3600.0
    P1_kPa = P1/1000.0
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    A_mm2 = W/(C*Kd*P1_kPa*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def subcritical_area(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    W = m*3600.0
    P1_kPa = P1/1000.0
    P2_kPa = P2/1000.0
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    A_mm2 = 17.9*W/(F2*Kd*Kc)*np.sqrt(T*Z/(MW*P1_kPa*(P1_kPa - P2_kPa)))
    return A_mm2*1e-6


def critical_pressure(k, P1):
    return P1*(2.0/(k + 1.0))**(k/(k - 1.0))


BASE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)


def test_api_example_critical():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # sqrt(348*0.9/51) = 2.478140
    # A = 24270/(0.024890*0.975*670)*2.478140 = 3699.0 mm^2
    assert API520_A_g(**BASE) == pytest.approx(3699.0e-6, rel=2e-4)


def test_api_example_subcritical():
    # r = 532/670 = 0.794030
    # F2 = sqrt(10.090909*0.659972*0.022597/0.205970) = 0.85477
    # sqrt(348*0.9/(51*670*138)) = 0.00814984
    # A = 17.9*24270/(0.85477*0.975)*0.00814984 = 4248.3 mm^2
    assert API520_A_g(P2=532E3, **BASE) == pytest.approx(4248.3e-6, rel=2e-4)


def test_hand_calculated_critical_k_1_4():
    # C = 0.03948*sqrt(1.4*(2/2.4)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300*1/28) = 447.08 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=28.0, k=1.4, P1=1e6)
    assert result == pytest.approx(447.08e-6, rel=2e-4)


def test_hand_calculated_subcritical_k_1_4():
    # r = 0.8
    # F2 = sqrt(3.5*0.727037*0.061765/0.2) = 0.886479
    # sqrt(300*1/(28*1000*200)) = 0.00731925
    # A = 17.9*3600/(0.886479*0.975)*0.00731925 = 545.69 mm^2
    result = API520_A_g(m=1.0, T=300.0, Z=1.0, MW=28.0, k=1.4, P1=1e6, P2=8e5)
    assert result == pytest.approx(545.69e-6, rel=2e-4)


@pytest.mark.parametrize("m,T,Z,MW,k,P1", [
    (0.5, 250.0, 0.8, 2.016, 1.41, 5e6),
    (3.0, 400.0, 1.0, 18.02, 1.31, 1.2e6),
    (12.0, 320.0, 0.95, 44.1, 1.13, 2e6),
    (1.0, 500.0, 1.05, 39.95, 1.667, 8e5),
])
def test_critical_various_gases(m, T, Z, MW, k, P1):
    # default P2 = 101325 Pa is below Pcf for all cases, so critical equation
    assert 101325.0 < critical_pressure(k, P1)
    expected = critical_area(m, T, Z, MW, k, P1)
    assert API520_A_g(m, T, Z, MW, k, P1) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("k", [1.05, 1.11, 1.3, 1.4, 1.667])
@pytest.mark.parametrize("fraction", [0.05, 0.5, 0.95])
def test_subcritical_range(k, fraction):
    P1 = 1e6
    Pcf = critical_pressure(k, P1)
    # P2 lies a given fraction of the way from Pcf to P1
    P2 = Pcf + fraction*(P1 - Pcf)
    expected = subcritical_area(2.0, 350.0, 0.92, 30.0, k, P1, P2)
    result = API520_A_g(2.0, 350.0, 0.92, 30.0, k, P1, P2=P2)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("k", [1.11, 1.4, 1.667])
def test_just_below_critical_pressure_uses_critical_equation(k):
    P1 = 1e6
    P2 = 0.99*critical_pressure(k, P1)
    expected = critical_area(2.0, 350.0, 0.92, 30.0, k, P1)
    result = API520_A_g(2.0, 350.0, 0.92, 30.0, k, P1, P2=P2)
    assert result == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("k", [1.11, 1.4, 1.667])
def test_just_above_critical_pressure_uses_subcritical_equation(k):
    P1 = 1e6
    P2 = 1.01*critical_pressure(k, P1)
    expected = subcritical_area(2.0, 350.0, 0.92, 30.0, k, P1, P2)
    result = API520_A_g(2.0, 350.0, 0.92, 30.0, k, P1, P2=P2)
    assert result == pytest.approx(expected, rel=1e-3)


def test_critical_correction_factors():
    # A = A(Kd=0.975, Kb=1, Kc=1)*0.975/(Kd*Kb*Kc)
    #   = 3699.0*0.975/(0.62*0.8*0.9) = 8079.1 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(8079.1e-6, rel=3e-4)


def test_subcritical_correction_factors():
    # A = 4248.3*0.975/(0.62*0.9) = 7423.2 mm^2
    result = API520_A_g(P2=532E3, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(7423.2e-6, rel=3e-4)


def test_subcritical_equation_has_no_Kb():
    # the sub-critical equation contains only F2, Kd and Kc
    result = API520_A_g(P2=532E3, Kb=0.7, **BASE)
    assert result == pytest.approx(4248.3e-6, rel=2e-4)


@pytest.mark.parametrize("P2", [101325.0, 532E3])
def test_area_proportional_to_mass_flow(P2):
    args = dict(BASE)
    single = API520_A_g(P2=P2, **args)
    args["m"] = 3.0*args["m"]
    assert API520_A_g(P2=P2, **args) == pytest.approx(3.0*single, rel=1e-10)


@pytest.mark.parametrize("P2", [101325.0, 532E3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    args = dict(BASE)
    original = API520_A_g(P2=P2, **args)
    args["T"] = 2.0*args["T"]
    args["Z"] = 0.5*args["Z"]
    args["MW"] = 4.0*args["MW"]
    # sqrt(2*0.5/4) = 0.5
    assert API520_A_g(P2=P2, **args) == pytest.approx(0.5*original, rel=1e-10)


def test_mass_flux_example():
    # (24270/3600)/3699.0e-6 = 6.741667/0.0036990 = 1822.6 kg/(s*m^2)
    flux = (24270/3600.)/API520_A_g(**BASE)
    assert flux == pytest.approx(1822.6, rel=2e-4)


# LOOKS WRONG: Kd is "0.62 when used with a rupture disc", I would expect 0.62 for sizing a rupture disk on its own, because a PRV with an upstream disk keeps the valve's Kd (0.975 preliminary) and applies Kc (0.9 if uncertified).
# LOOKS WRONG: P2 is described as "built-up backpressure", I would expect total absolute backpressure (superimposed plus built-up), because the sub-critical equation needs the actual outlet pressure and the default 101325 Pa is atmospheric.
