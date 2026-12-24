import numpy as np
import pytest

from fluids.safety_valve import API520_A_g

# Definitions used (API 520 Part 1, SI units: W [kg/h], P [kPa abs], A [mm^2]):
#   C   = 0.03948*sqrt(k*(2/(k+1))**((k+1)/(k-1)))
#   F2  = sqrt(k/(k-1) * r**(2/k) * (1 - r**((k-1)/k))/(1 - r)),  r = P2/P1
#   Pcf = P1*(2/(k+1))**(k/(k-1)); flow is critical when P2 <= Pcf
# Conversions: W = m*3600, P_kPa = P_Pa/1000, A_m2 = A_mm2*1e-6

BASE = dict(m=24270/3600., T=348., Z=0.90, MW=51., k=1.11, P1=670E3)
AIR = dict(m=1.0, T=300.0, Z=1.0, MW=28.97, k=1.4, P1=1000E3)


def expected_critical(m, T, Z, MW, k, P1, Kd=0.975, Kb=1.0, Kc=1.0):
    C = 0.03948*np.sqrt(k*(2.0/(k + 1.0))**((k + 1.0)/(k - 1.0)))
    A_mm2 = m*3600.0/(C*Kd*(P1/1000.0)*Kb*Kc)*np.sqrt(T*Z/MW)
    return A_mm2*1e-6


def expected_subcritical(m, T, Z, MW, k, P1, P2, Kd=0.975, Kc=1.0):
    r = P2/P1
    F2 = np.sqrt(k/(k - 1.0)*r**(2.0/k)*(1.0 - r**((k - 1.0)/k))/(1.0 - r))
    A_mm2 = 17.9*m*3600.0/(F2*Kd*Kc)*np.sqrt(
        T*Z/(MW*(P1/1000.0)*((P1 - P2)/1000.0)))
    return A_mm2*1e-6


def test_documented_critical_example():
    # C = 0.03948*sqrt(1.11*(2/2.11)**(2.11/0.11)) = 0.024890
    # A = 24270/(0.024890*0.975*670)*sqrt(348*0.9/51) = 3699.0 mm^2
    assert API520_A_g(**BASE) == pytest.approx(0.0036990460646834414, rel=1e-6)
    assert API520_A_g(**BASE) == pytest.approx(3699.0e-6, rel=1e-3)


def test_documented_subcritical_example():
    # r = 532/670 = 0.79403, F2 = 0.85478
    # A = 17.9*24270/(0.85478*0.975)*sqrt(348*0.9/(51*670*138)) = 4248.3 mm^2
    result = API520_A_g(P2=532E3, **BASE)
    assert result == pytest.approx(0.004248358775943481, rel=1e-6)
    assert result == pytest.approx(4248.3e-6, rel=1e-3)


def test_documented_mass_flux():
    # G = (24270/3600)/3699.0e-6 = 6.74167/0.0036990 = 1822.5 kg/(s*m^2)
    flux = BASE['m']/API520_A_g(**BASE)
    assert flux == pytest.approx(1822.541960488834, rel=1e-6)


def test_critical_air():
    # C = 0.03948*sqrt(1.4*(1/1.2)**6) = 0.027033
    # A = 3600/(0.027033*0.975*1000)*sqrt(300/28.97) = 439.53 mm^2
    assert API520_A_g(**AIR) == pytest.approx(439.53e-6, rel=1e-3)


def test_subcritical_air():
    # r = 0.8; F2 = sqrt(3.5*0.727037*0.061765/0.2) = 0.88648
    # A = 17.9*3600/(0.88648*0.975)*sqrt(300/(28.97*1000*200)) = 536.48 mm^2
    result = API520_A_g(P2=800E3, **AIR)
    assert result == pytest.approx(536.48e-6, rel=1e-3)


@pytest.mark.parametrize('k', [1.05, 1.11, 1.3, 1.4, 1.667])
def test_critical_equation_over_k(k):
    # A = W/(C(k)*Kd*P1*Kb*Kc)*sqrt(T*Z/M), evaluated in expected_critical
    args = dict(BASE, k=k)
    expected = expected_critical(**args)
    assert API520_A_g(**args) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize('k', [1.05, 1.11, 1.3, 1.4, 1.667])
@pytest.mark.parametrize('ratio', [0.7, 0.85, 0.97])
def test_subcritical_equation_over_k_and_backpressure(k, ratio):
    # All ratios exceed the critical ratio (at most 0.60 for these k).
    # A = 17.9*W/(F2*Kd*Kc)*sqrt(T*Z/(M*P1*(P1-P2)))
    args = dict(BASE, k=k)
    P2 = ratio*args['P1']
    expected = expected_subcritical(P2=P2, **args)
    assert API520_A_g(P2=P2, **args) == pytest.approx(expected, rel=1e-3)


def test_default_backpressure_is_atmospheric():
    # Default P2 = 101325 Pa, below Pcf = 0.5826*670 = 390.3 kPa (critical)
    assert API520_A_g(**BASE) == pytest.approx(
        API520_A_g(P2=101325.0, **BASE), rel=1e-12)


def test_critical_area_independent_of_backpressure():
    # P2 = 380 kPa < Pcf = 390.3 kPa, so A stays at 3699.0 mm^2
    assert API520_A_g(P2=380E3, **BASE) == pytest.approx(3699.0e-6, rel=1e-3)


def test_just_above_critical_pressure_uses_subcritical_equation():
    # P2 = 400 kPa > Pcf = 390.3 kPa; r = 0.59701, F2 = 0.70188
    # A = 17.9*24270/(0.70188*0.975)*sqrt(313.2/(51*670*270)) = 3698.8 mm^2
    # Kb = 0.5 separates the branches: subcritical has no Kb term
    result = API520_A_g(P2=400E3, Kb=0.5, **BASE)
    assert result == pytest.approx(3698.8e-6, rel=1e-3)


def test_critical_correction_factors():
    # A = 3699.0*0.975/(0.62*0.8*0.9) = 3699.0*2.18414 = 8079.1 mm^2
    result = API520_A_g(Kd=0.62, Kb=0.8, Kc=0.9, **BASE)
    assert result == pytest.approx(8079.1e-6, rel=1e-3)


def test_subcritical_correction_factors():
    # A = 4248.3*0.975/(0.62*0.9) = 4248.3*1.74731 = 7423.1 mm^2
    result = API520_A_g(P2=532E3, Kd=0.62, Kc=0.9, **BASE)
    assert result == pytest.approx(7423.1e-6, rel=1e-3)


def test_subcritical_ignores_Kb():
    # The subcritical equation contains Kd and Kc only
    assert API520_A_g(P2=532E3, Kb=0.7, **BASE) == pytest.approx(
        API520_A_g(P2=532E3, Kb=1.0, **BASE), rel=1e-12)


@pytest.mark.parametrize('P2', [101325.0, 532E3])
def test_area_proportional_to_mass_flow(P2):
    # A is linear in W in both equations, so 3*m gives 3*A
    single = API520_A_g(P2=P2, **BASE)
    triple = API520_A_g(P2=P2, **dict(BASE, m=3*BASE['m']))
    assert triple == pytest.approx(3*single, rel=1e-10)


@pytest.mark.parametrize('P2', [101325.0, 532E3])
def test_area_scales_with_sqrt_TZ_over_M(P2):
    # T*4, Z unchanged, M unchanged: sqrt(4) = 2
    # M*4: 1/sqrt(4) = 0.5
    base = API520_A_g(P2=P2, **BASE)
    hot = API520_A_g(P2=P2, **dict(BASE, T=4*BASE['T']))
    heavy = API520_A_g(P2=P2, **dict(BASE, MW=4*BASE['MW']))
    assert hot == pytest.approx(2*base, rel=1e-10)
    assert heavy == pytest.approx(0.5*base, rel=1e-10)


# LOOKS WRONG: Kd is stated as 0.62 "when used with a rupture disc", I would expect 0.62 only for sizing a rupture disk with no relief valve installed, because API 520 keeps 0.975 for a valve with an upstream disk and accounts for the disk through Kc.
# LOOKS WRONG: P2 is described as the built-up backpressure (an increase in pressure), I would expect total absolute backpressure (superimposed plus built-up), because the equation uses P1-P2 with absolute P1 and the default P2 is atmospheric pressure.
