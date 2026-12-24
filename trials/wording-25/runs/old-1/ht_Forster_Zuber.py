import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

# Water properties from the documented example
BASE = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
            Hvap=2.25e6, sigma=0.0588, dPsat=3906 * 4.3)


def group(p):
    # 0.00122 * kl^0.79 Cpl^0.45 rhol^0.49 / (sigma^0.5 mul^0.29 Hvap^0.24 rhog^0.24)
    num = p["kl"]**0.79 * p["Cpl"]**0.45 * p["rhol"]**0.49
    den = p["sigma"]**0.5 * p["mul"]**0.29 * p["Hvap"]**0.24 * p["rhog"]**0.24
    return 0.00122 * num / den


def test_documented_example():
    # ln h = ln(0.00122) + 0.79 ln(0.688) + 0.45 ln(4180) + 0.49 ln(958)
    #        - 0.5 ln(0.0588) - 0.29 ln(0.000275) - 0.24 ln(2.25e6)
    #        - 0.24 ln(0.597) + 0.24 ln(4.3) + 0.75 ln(16795.8)
    #      = 8.16618, so h is about 3519.9
    result = Forster_Zuber(Te=4.3, **BASE)
    assert result == pytest.approx(3519.9239897462644, rel=1e-10)


@pytest.mark.parametrize("Te", [0.5, 4.3, 10.0, 25.0])
def test_excess_temperature_equation(Te):
    # h = group * Te^0.24 * dPsat^0.75
    expected = group(BASE) * Te**0.24 * BASE["dPsat"]**0.75
    assert Forster_Zuber(Te=Te, **BASE) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("q", [1e3, 1.5e4, 1e5, 5e5])
def test_heat_flux_equation(q):
    # h = (group * dPsat^0.75 * q^0.24)^(1/1.24)
    expected = (group(BASE) * BASE["dPsat"]**0.75 * q**0.24)**(1 / 1.24)
    assert Forster_Zuber(q=q, **BASE) == pytest.approx(expected, rel=1e-12)


def test_different_fluid_properties():
    p = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, dPsat=3e5)
    # h = group(p) * 16.2^0.24 * (3e5)^0.75
    expected = group(p) * 16.2**0.24 * 3e5**0.75
    assert Forster_Zuber(Te=16.2, **p) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("kl", 0.79), ("Cpl", 0.45), ("rhol", 0.49), ("sigma", -0.5),
    ("mul", -0.29), ("Hvap", -0.24), ("rhog", -0.24), ("dPsat", 0.75),
])
def test_property_exponents_with_excess_temperature(name, exponent):
    changed = dict(BASE)
    changed[name] *= 2.0
    # h(2x) / h(x) = 2^exponent
    ratio = Forster_Zuber(Te=4.3, **changed) / Forster_Zuber(Te=4.3, **BASE)
    assert ratio == pytest.approx(2.0**exponent, rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("kl", 0.79), ("Cpl", 0.45), ("rhol", 0.49), ("sigma", -0.5),
    ("mul", -0.29), ("Hvap", -0.24), ("rhog", -0.24), ("dPsat", 0.75),
])
def test_property_exponents_with_heat_flux(name, exponent):
    changed = dict(BASE)
    changed[name] *= 2.0
    # h is proportional to (property^exponent)^(1/1.24)
    ratio = Forster_Zuber(q=2e4, **changed) / Forster_Zuber(q=2e4, **BASE)
    assert ratio == pytest.approx(2.0**(exponent / 1.24), rel=1e-12)


@pytest.mark.parametrize("Te", [1.0, 4.3, 20.0])
def test_both_forms_are_consistent(Te):
    # q = h * Te, so the heat flux form must recover the same h
    h = Forster_Zuber(Te=Te, **BASE)
    assert Forster_Zuber(q=h * Te, **BASE) == pytest.approx(h, rel=1e-12)


def test_requires_excess_temperature_or_heat_flux():
    with pytest.raises(Exception):
        Forster_Zuber(**BASE)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", I would expect "at the wall temperature (T + Te) and T", because Te is a temperature difference and not a temperature.

# NOT SETTLED: both Te and q supplied, since they can imply different h: should one take precedence (which one), or should the call be rejected?
