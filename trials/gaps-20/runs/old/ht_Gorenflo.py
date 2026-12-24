import numpy as np
import pytest

from ht.boiling_nucleic import Gorenflo

WATER = '7732-18-5'
Q0 = 20000.0
RA0 = 0.4e-6
RTOL = 1e-9


def F_general(pr):
    return 1.2*pr**0.27 + (2.5 + 1.0/(1.0 - pr))*pr


def n_general(pr):
    return 0.9 - 0.3*pr**0.3


def F_water(pr):
    return 1.73*pr**0.27 + (6.1 + 0.68/(1.0 - pr))*pr**2


def n_water(pr):
    return 0.9 - 0.3*pr**0.15


def test_general_fluid_at_reference_heat_flux():
    # p* = 0.1; F = 1.2*0.1^0.27 + (2.5 + 1/0.9)*0.1 = 0.644438 + 0.361111 = 1.005550
    # q = q0 and Ra = Ra0, so h = 4000*1.005550 = ~4022.20
    expected = 4000.0*F_general(0.1)
    result = Gorenflo(P=1e6, Pc=1e7, q=Q0, h0=4000.0)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_general_fluid_heat_flux_exponent():
    # n = 0.9 - 0.3*0.1^0.3 = 0.749644; (1e5/2e4)^n = 5^0.749644 = ~3.3418
    # h = ~4022.20*3.3418 = ~13441
    expected = 4000.0*F_general(0.1)*5.0**n_general(0.1)
    result = Gorenflo(P=1e6, Pc=1e7, q=1e5, h0=4000.0)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_general_fluid_higher_reduced_pressure():
    # p* = 0.5; F = 1.2*0.5^0.27 + (2.5 + 1/0.5)*0.5 = 0.995183 + 2.25 = 3.245183
    # h = 4000*3.245183 = ~12980.7
    expected = 4000.0*F_general(0.5)
    result = Gorenflo(P=5e6, Pc=1e7, q=Q0, h0=4000.0)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_roughness_correction():
    # C_W = (1e-6/0.4e-6)^0.133 = 2.5^0.133 = ~1.12961
    # h = ~4022.20*1.12961 = ~4543.5
    expected = 4000.0*F_general(0.1)*(1e-6/RA0)**0.133
    result = Gorenflo(P=1e6, Pc=1e7, q=Q0, h0=4000.0, Ra=1e-6)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_default_roughness_is_reference_roughness():
    # Ra defaults to 0.4 um = Ra0, so C_W = 1
    default = Gorenflo(P=1e6, Pc=1e7, q=5e4, h0=4000.0)
    explicit = Gorenflo(P=1e6, Pc=1e7, q=5e4, h0=4000.0, Ra=RA0)
    assert np.isclose(default, explicit, rtol=RTOL, atol=0)


def test_water_documented_example():
    # p* = 3e5/22048320 = 0.0136065
    # F = 1.73*p*^0.27 + (6.1 + 0.68/(1 - p*))*p*^2 = 0.542198 + 0.001257 = 0.543455
    # q = q0, so h = h0*F; the documented result 3043.3446 implies h0 = 5600
    result = Gorenflo(3e5, 22048320., q=2e4, CASRN=WATER)
    assert np.isclose(result, 3043.344595525422, rtol=RTOL, atol=0)


def test_water_heat_flux_exponent():
    # n = 0.9 - 0.3*p*^0.15 = 0.742535; 5^n = ~3.3038
    # h = 3043.3446*3.3038 = ~10054
    pr = 3e5/22048320.
    expected = 3043.344595525422*5.0**n_water(pr)
    result = Gorenflo(3e5, 22048320., q=1e5, CASRN=WATER)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_water_higher_reduced_pressure():
    # p* = 0.5; F = 1.73*0.5^0.27 + (6.1 + 0.68/0.5)*0.25 = ~1.43471 + 1.865 = ~3.29971
    # h0 = 5600 (implied by the documented example); h = 5600*F = ~18478
    expected = 5600.0*F_water(0.5)
    result = Gorenflo(P=11e6, Pc=22e6, q=Q0, CASRN=WATER)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


@pytest.mark.parametrize('Te', [2.0, 5.0, 15.0])
def test_excess_temperature_general_fluid(Te):
    # q = h*Te, so h = A*(h*Te/q0)^n with A = h0*F
    # which gives h = (A*(Te/q0)^n)^(1/(1 - n)); p* = 0.1
    n = n_general(0.1)
    expected = (4000.0*F_general(0.1)*(Te/Q0)**n)**(1.0/(1.0 - n))
    result = Gorenflo(P=1e6, Pc=1e7, Te=Te, h0=4000.0)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


def test_excess_temperature_water_with_roughness():
    # h = (h0*C_W*F*(Te/q0)^n)^(1/(1 - n)), with h0 = 5600, p* = 0.1,
    # C_W = 2.5^0.133, Te = 8 K
    n = n_water(0.1)
    A = 5600.0*(1e-6/RA0)**0.133*F_water(0.1)
    expected = (A*(8.0/Q0)**n)**(1.0/(1.0 - n))
    result = Gorenflo(P=2.2e6, Pc=22e6, Te=8.0, CASRN=WATER, Ra=1e-6)
    assert np.isclose(result, expected, rtol=RTOL, atol=0)


@pytest.mark.parametrize('q', [1e3, 2e4, 3e5])
def test_heat_flux_and_excess_temperature_agree(q):
    # Te = q/h must reproduce the same h
    h_from_q = Gorenflo(P=2e6, Pc=1e7, q=q, h0=3000.0)
    h_from_Te = Gorenflo(P=2e6, Pc=1e7, Te=q/h_from_q, h0=3000.0)
    assert np.isclose(h_from_Te, h_from_q, rtol=RTOL, atol=0)


# NOT SETTLED: The docstring does not say which wins when both h0 and CASRN are given, or whether water's CASRN still selects the water equations then; should h0 replace only the tabulated value, as I would expect?
# NOT SETTLED: The roughness exponent is documented as 0.133, but I recall the VDI Heat Atlas using 2/15 (0.13333); which is intended?
# NOT SETTLED: The reference h0 values for fluids other than water are not given, and the notes mention both a newer set and second-edition values; which table and values should CASRN lookups use?
# NOT SETTLED: The docstring says either q or Te may be specified but not what happens if both are; should that raise an error, or which one takes precedence?
