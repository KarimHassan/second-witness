import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

# Every property equal to 1 reduces the prefactor to 0.00122.
# dPsat = 1e4 gives dPsat**0.75 = 1e3, so C = 0.00122 * 1e3 = 1.22.
UNIT = dict(rhol=1.0, rhog=1.0, mul=1.0, kl=1.0, Cpl=1.0, Hvap=1.0,
            sigma=1.0, dPsat=1e4)

# Water example from the documentation
WATER = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
             Hvap=2.25e6, sigma=0.0588, dPsat=3906 * 4.3)

# Exponent of each property in the documented equation
EXPONENTS = {
    "kl": 0.79,
    "Cpl": 0.45,
    "rhol": 0.49,
    "sigma": -0.5,
    "mul": -0.29,
    "Hvap": -0.24,
    "rhog": -0.24,
    "dPsat": 0.75,
}


def test_unit_properties_with_Te_of_one():
    # h = 1.22 * 1**0.24 = 1.22
    assert Forster_Zuber(Te=1.0, **UNIT) == pytest.approx(1.22, rel=1e-10)


def test_unit_properties_with_Te_of_ten():
    # h = 1.22 * 10**0.24
    expected = 1.22 * 10**0.24
    assert Forster_Zuber(Te=10.0, **UNIT) == pytest.approx(expected, rel=1e-10)


def test_unit_properties_with_q_of_one():
    # h = (1.22 * 1**0.24)**(1/1.24)
    expected = 1.22**(1 / 1.24)
    assert Forster_Zuber(q=1.0, **UNIT) == pytest.approx(expected, rel=1e-10)


def test_unit_properties_with_large_q():
    # h = (1.22 * 1e5**0.24)**(1/1.24); 1e5**0.24 = 10**1.2
    expected = (1.22 * 10**1.2)**(1 / 1.24)
    assert Forster_Zuber(q=1e5, **UNIT) == pytest.approx(expected, rel=1e-10)


def test_documented_water_example():
    # ln h = ln(0.00122) + 0.79 ln(0.688) + 0.45 ln(4180) + 0.49 ln(958)
    #        - 0.5 ln(0.0588) - 0.29 ln(0.275e-3) - 0.24 ln(2.25e6)
    #        - 0.24 ln(0.597) + 0.24 ln(4.3) + 0.75 ln(16795.8)
    #      = 8.1662, so h = 3519.92
    assert Forster_Zuber(Te=4.3, **WATER) == pytest.approx(3519.9239897462644, rel=1e-10)


def test_water_q_form_recovers_Te_form():
    # q = h*Te = 3519.9239897462644 * 4.3 must return the same h
    h = 3519.9239897462644
    assert Forster_Zuber(q=h * 4.3, **WATER) == pytest.approx(h, rel=1e-10)


@pytest.mark.parametrize("name", sorted(EXPONENTS))
def test_property_exponent_with_Te(name):
    # Doubling one property multiplies h by 2**exponent
    base = Forster_Zuber(Te=4.3, **WATER)
    changed = dict(WATER, **{name: 2 * WATER[name]})
    ratio = Forster_Zuber(Te=4.3, **changed) / base
    assert ratio == pytest.approx(2**EXPONENTS[name], rel=1e-10)


@pytest.mark.parametrize("name", sorted(EXPONENTS))
def test_property_exponent_with_q(name):
    # h**1.24 is proportional to property**exponent, so h scales by
    # 2**(exponent/1.24)
    base = Forster_Zuber(q=2e4, **WATER)
    changed = dict(WATER, **{name: 2 * WATER[name]})
    ratio = Forster_Zuber(q=2e4, **changed) / base
    assert ratio == pytest.approx(2**(EXPONENTS[name] / 1.24), rel=1e-10)


def test_Te_exponent():
    # h is proportional to Te**0.24
    ratio = Forster_Zuber(Te=8.6, **WATER) / Forster_Zuber(Te=4.3, **WATER)
    assert ratio == pytest.approx(2**0.24, rel=1e-10)


def test_q_exponent():
    # h is proportional to q**(0.24/1.24)
    ratio = Forster_Zuber(q=4e4, **WATER) / Forster_Zuber(q=2e4, **WATER)
    assert ratio == pytest.approx(2**(0.24 / 1.24), rel=1e-10)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", I would expect it between the wall temperature (Tsat + Te) and Tsat, because Te is an excess temperature rather than a temperature at which to evaluate pressure.

# NOT SETTLED: Te and q are both optional and may both be supplied; which one should take precedence, or should that be rejected?

# WORDING: "for a evaporator" should be "for an evaporator".
# WORDING: "Hvap ... at P" refers to a pressure P that is not defined; it should say "at the saturation pressure".
