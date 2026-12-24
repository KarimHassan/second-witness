import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

UNIT = dict(rhol=1.0, rhog=1.0, mul=1.0, kl=1.0, Cpl=1.0, Hvap=1.0,
            sigma=1.0, dPsat=1.0)

WATER = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
             Hvap=2.25e6, sigma=0.0588, dPsat=3906 * 4.3)

# Exponent of each property in the documented equation
EXPONENTS = [
    ("kl", 0.79),
    ("Cpl", 0.45),
    ("rhol", 0.49),
    ("sigma", -0.5),
    ("mul", -0.29),
    ("Hvap", -0.24),
    ("rhog", -0.24),
    ("dPsat", 0.75),
]


def water_group():
    # 0.00122 * k^0.79 Cp^0.45 rhoL^0.49 / (sigma^0.5 mu^0.29 H^0.24 rhoV^0.24) * dP^0.75
    return (0.00122 * 0.688**0.79 * 4180.0**0.45 * 958.0**0.49
            / (0.0588**0.5 * 0.275e-3**0.29 * 2.25e6**0.24 * 0.597**0.24)
            * (3906 * 4.3)**0.75)


def test_documented_example():
    # ln h = ln(0.00122) + 7.22835 (property group) + 0.24 ln(4.3) + 0.75 ln(16795.8)
    #      = -6.70890 + 7.22835 + 0.35007 + 7.29667 = 8.16619, so h = 3519.9
    h = Forster_Zuber(Te=4.3, **WATER)
    assert h == pytest.approx(3519.9239897462644, rel=1e-10)


def test_water_with_excess_temperature_matches_equation():
    expected = water_group() * 4.3**0.24  # group * Te^0.24
    assert Forster_Zuber(Te=4.3, **WATER) == pytest.approx(expected, rel=1e-12)


def test_water_with_heat_flux_matches_equation():
    expected = (water_group() * 20000.0**0.24)**(1 / 1.24)  # [group * q^0.24]^(1/1.24)
    assert Forster_Zuber(q=20000.0, **WATER) == pytest.approx(expected, rel=1e-12)


def test_unit_inputs_with_excess_temperature_give_leading_constant():
    # 0.00122 * 1 * 1 = 0.00122
    assert Forster_Zuber(Te=1.0, **UNIT) == pytest.approx(0.00122, rel=1e-12)


def test_unit_inputs_with_heat_flux():
    # (0.00122 * 1)^(1/1.24)
    expected = 0.00122**(1 / 1.24)
    assert Forster_Zuber(q=1.0, **UNIT) == pytest.approx(expected, rel=1e-12)


def test_pressure_difference_exact_power():
    # 10000^0.75 = 1000, so h = 0.00122 * 1000 = 1.22
    inputs = dict(UNIT, dPsat=10000.0)
    assert Forster_Zuber(Te=1.0, **inputs) == pytest.approx(1.22, rel=1e-12)


@pytest.mark.parametrize("name, exponent", EXPONENTS)
def test_property_exponent_with_excess_temperature(name, exponent):
    inputs = dict(UNIT, **{name: 7.0})
    expected = 0.00122 * 7.0**exponent  # all other factors are 1
    assert Forster_Zuber(Te=1.0, **inputs) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name, exponent", EXPONENTS)
def test_property_exponent_with_heat_flux(name, exponent):
    inputs = dict(UNIT, **{name: 7.0})
    expected = (0.00122 * 7.0**exponent)**(1 / 1.24)  # q = 1
    assert Forster_Zuber(q=1.0, **inputs) == pytest.approx(expected, rel=1e-12)


def test_excess_temperature_exponent():
    # 0.00122 * 7^0.24
    expected = 0.00122 * 7.0**0.24
    assert Forster_Zuber(Te=7.0, **UNIT) == pytest.approx(expected, rel=1e-12)


def test_heat_flux_exponent():
    # (0.00122 * 7^0.24)^(1/1.24)
    expected = (0.00122 * 7.0**0.24)**(1 / 1.24)
    assert Forster_Zuber(q=7.0, **UNIT) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Te", np.array([0.5, 4.3, 10.0, 25.0]))
def test_heat_flux_and_excess_temperature_forms_agree(Te):
    Te = float(Te)
    h = Forster_Zuber(Te=Te, **WATER)
    q = h * Te  # definition of the heat transfer coefficient
    assert Forster_Zuber(q=q, **WATER) == pytest.approx(h, rel=1e-10)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", but I would expect it between the wall temperature (Tsat + Te) and Tsat, because Te is an excess temperature and not an absolute one.
# NOT SETTLED: both Te and q may be supplied and could be inconsistent; which one should take precedence, or should this be rejected?
