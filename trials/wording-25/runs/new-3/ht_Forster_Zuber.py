import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

# All properties equal to 1 make the property group equal to 1.
# dPsat = 1e4 gives dPsat^0.75 = 1e3, so 0.00122*1e3 = 1.22.
UNIT = dict(rhol=1.0, rhog=1.0, mul=1.0, kl=1.0, Cpl=1.0, Hvap=1.0,
            sigma=1.0, dPsat=1e4)

# Water inputs from the documented example
WATER = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
             Hvap=2.25e6, sigma=0.0588, dPsat=3906 * 4.3)


def property_group(p):
    # kl^0.79 Cpl^0.45 rhol^0.49 / (sigma^0.5 mul^0.29 Hvap^0.24 rhog^0.24)
    numerator = p["kl"]**0.79 * p["Cpl"]**0.45 * p["rhol"]**0.49
    denominator = (p["sigma"]**0.5 * p["mul"]**0.29 * p["Hvap"]**0.24
                   * p["rhog"]**0.24)
    return numerator / denominator


def test_unit_properties_with_Te():
    # h = 0.00122 * 1 * 1^0.24 * (1e4)^0.75 = 0.00122 * 1000 = 1.22
    assert Forster_Zuber(Te=1.0, **UNIT) == pytest.approx(1.22, rel=1e-12)


def test_unit_properties_with_q():
    # h = [0.00122 * 1 * 1000 * 1^0.24]^(1/1.24) = 1.22^(1/1.24)
    expected = 1.22**(1 / 1.24)
    assert Forster_Zuber(q=1.0, **UNIT) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("kl", 0.79),
    ("Cpl", 0.45),
    ("rhol", 0.49),
    ("sigma", -0.5),
    ("mul", -0.29),
    ("Hvap", -0.24),
    ("rhog", -0.24),
    ("dPsat", 0.75),
    ("Te", 0.24),
])
def test_exponents_with_Te(name, exponent):
    inputs = dict(UNIT, Te=1.0)
    inputs[name] *= 16.0
    # baseline h = 1.22; scaling one input by 16 gives 1.22 * 16^exponent
    expected = 1.22 * 16.0**exponent
    assert Forster_Zuber(**inputs) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("kl", 0.79),
    ("Cpl", 0.45),
    ("rhol", 0.49),
    ("sigma", -0.5),
    ("mul", -0.29),
    ("Hvap", -0.24),
    ("rhog", -0.24),
    ("dPsat", 0.75),
    ("q", 0.24),
])
def test_exponents_with_q(name, exponent):
    inputs = dict(UNIT, q=1.0)
    inputs[name] *= 16.0
    # h = (1.22 * 16^exponent)^(1/1.24)
    expected = (1.22 * 16.0**exponent)**(1 / 1.24)
    assert Forster_Zuber(**inputs) == pytest.approx(expected, rel=1e-12)


def test_water_with_Te():
    # h = 0.00122 * group * 4.3^0.24 * (3906*4.3)^0.75
    expected = (0.00122 * property_group(WATER) * 4.3**0.24
                * (3906 * 4.3)**0.75)
    assert Forster_Zuber(Te=4.3, **WATER) == pytest.approx(expected, rel=1e-12)


def test_water_documented_example():
    # value printed in the documented example
    result = Forster_Zuber(Te=4.3, **WATER)
    assert result == pytest.approx(3519.9239897462644, rel=1e-12)


def test_water_with_q():
    # h = [0.00122 * group * (3906*4.3)^0.75 * q^0.24]^(1/1.24), q = 2e4
    expected = (0.00122 * property_group(WATER) * (3906 * 4.3)**0.75
                * 2e4**0.24)**(1 / 1.24)
    assert Forster_Zuber(q=2e4, **WATER) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Te", [0.5, 4.3, 25.0])
def test_q_and_Te_forms_are_consistent(Te):
    h = Forster_Zuber(Te=Te, **WATER)
    # q = h*Te, so h^1.24 = A*Te^0.24*h = A*q^0.24 recovers the same h
    q = h * Te
    assert Forster_Zuber(q=q, **WATER) == pytest.approx(h, rel=1e-12)


def test_result_is_finite_and_positive():
    values = [Forster_Zuber(Te=4.3, **WATER), Forster_Zuber(q=2e4, **WATER)]
    assert np.all(np.isfinite(values))
    assert np.all(np.array(values) > 0)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", but I would expect "at the wall temperature and the saturation temperature", because Te is defined as an excess temperature and not as an absolute one.

# NOT SETTLED: both Te and q may be supplied, and they can disagree; should one take precedence, or should this be rejected?

# WORDING: "a evaporator" should be "an evaporator".
