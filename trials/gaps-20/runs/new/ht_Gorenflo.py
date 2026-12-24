import numpy as np
import pytest

from ht.boiling_nucleic import Gorenflo

WATER = '7732-18-5'
ETHANOL = '64-17-5'
PC_WATER = 22048320.0


def F_other(p):
    return 1.2*p**0.27 + (2.5 + 1.0/(1.0 - p))*p


def F_water(p):
    return 1.73*p**0.27 + (6.1 + 0.68/(1.0 - p))*p**2


def n_other(p):
    return 0.9 - 0.3*p**0.3


def n_water(p):
    return 0.9 - 0.3*p**0.15


def test_documented_water_example():
    # p* = 3e5/22048320 = 0.0136065; F = 0.542196 + 6.789380*0.000185136 = 0.543453
    # q = q0 and Ra = Ra0, so h = 5600*0.543453 = 3043.34
    h = Gorenflo(3E5, PC_WATER, q=2E4, CASRN=WATER)
    assert h == pytest.approx(3043.344595525422, rel=1e-10)


@pytest.mark.parametrize('p', [0.01, 0.1, 0.5, 0.9])
def test_other_fluid_pressure_function_at_reference_flux(p):
    # q/q0 = 1 and Ra/Ra0 = 1, so h = h0*[1.2p^0.27 + (2.5 + 1/(1-p))p]
    expected = 5000.0*F_other(p)
    h = Gorenflo(p*1e6, 1e6, q=2e4, h0=5000.0)
    assert h == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('p', [0.01, 0.1, 0.5, 0.9])
def test_water_pressure_function_at_reference_flux(p):
    # h0 = 5600 (reproduces the documented example)
    # h = 5600*[1.73p^0.27 + (6.1 + 0.68/(1-p))p^2]
    expected = 5600.0*F_water(p)
    h = Gorenflo(p*PC_WATER, PC_WATER, q=2e4, CASRN=WATER)
    assert h == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('q', [5e3, 1e5, 5e5])
def test_other_fluid_heat_flux_exponent(q):
    # p* = 0.2, n = 0.9 - 0.3*0.2^0.3; h = 4000*F(0.2)*(q/20000)^n
    expected = 4000.0*F_other(0.2)*(q/2e4)**n_other(0.2)
    h = Gorenflo(2e5, 1e6, q=q, h0=4000.0)
    assert h == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('q', [5e3, 1e5, 5e5])
def test_water_heat_flux_exponent(q):
    # p* = 0.2, n = 0.9 - 0.3*0.2^0.15; h = 5600*F(0.2)*(q/20000)^n
    expected = 5600.0*F_water(0.2)*(q/2e4)**n_water(0.2)
    h = Gorenflo(0.2*PC_WATER, PC_WATER, q=q, CASRN=WATER)
    assert h == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('Ra', [1e-7, 1.6e-6, 1e-5])
def test_roughness_correction(Ra):
    # h = 4000*F(0.2)*(Ra/0.4e-6)^0.133 at q = q0
    expected = 4000.0*F_other(0.2)*(Ra/4e-7)**0.133
    h = Gorenflo(2e5, 1e6, q=2e4, h0=4000.0, Ra=Ra)
    assert h == pytest.approx(expected, rel=1e-10)


def test_excess_temperature_other_fluid():
    # q = h*Te and h = A*q^n, so h = (A*Te^n)^(1/(1-n))
    # A = 4000*F(0.2)/20000^n
    n = n_other(0.2)
    A = 4000.0*F_other(0.2)/2e4**n
    expected = (A*10.0**n)**(1.0/(1.0 - n))
    h = Gorenflo(2e5, 1e6, Te=10.0, h0=4000.0)
    assert h == pytest.approx(expected, rel=1e-10)


def test_excess_temperature_water_with_roughness():
    # h = (A*Te^n)^(1/(1-n)), A = 5600*F(0.2)*(1e-6/4e-7)^0.133/20000^n
    n = n_water(0.2)
    A = 5600.0*F_water(0.2)*(1e-6/4e-7)**0.133/2e4**n
    expected = (A*8.0**n)**(1.0/(1.0 - n))
    h = Gorenflo(0.2*PC_WATER, PC_WATER, Te=8.0, CASRN=WATER, Ra=1e-6)
    assert h == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize('q', [1e3, 2e4, 3e5])
def test_heat_flux_and_excess_temperature_are_consistent(q):
    # Te = q/h must give back the same h
    h_q = Gorenflo(3e5, 4e6, q=q, h0=3000.0)
    h_Te = Gorenflo(3e5, 4e6, Te=q/h_q, h0=3000.0)
    assert h_Te == pytest.approx(h_q, rel=1e-9)


def test_listed_non_water_fluid_uses_general_pressure_function():
    # h0 cancels in the ratio: h(p*=0.3)/h(p*=0.1) = F(0.3)/F(0.1) at q = q0
    h_high = Gorenflo(3e5, 1e6, q=2e4, CASRN=ETHANOL)
    h_low = Gorenflo(1e5, 1e6, q=2e4, CASRN=ETHANOL)
    assert h_high/h_low == pytest.approx(F_other(0.3)/F_other(0.1), rel=1e-10)


def test_unlisted_fluid_raises():
    with pytest.raises(Exception):
        Gorenflo(1e5, 1e6, q=2e4, CASRN='0-00-0')


# LOOKS WRONG: the example states a heat flux of "2E4 W/m^2/K", I would expect W/m^2, because W/m^2/K is the unit of a heat transfer coefficient.
# LOOKS WRONG: the Notes refer to "reference heat fluxes", I would expect "reference heat transfer coefficients", because the values listed (h0) are in W/m^2/K and the reference heat flux is the single value q0 = 20000 W/m^2.
# LOOKS WRONG: the water pressure function ends in "p^2", I would expect "p^{*2}", because every other term uses the reduced pressure and p is otherwise undefined.

# NOT SETTLED: both q and Te may be passed, and the documentation does not say which wins; should this use q, use Te, or raise an error?
# NOT SETTLED: both h0 and CASRN may be passed, and the documentation does not say how they combine; does h0 override the tabulated value, and does a water CASRN still select the water equations?
