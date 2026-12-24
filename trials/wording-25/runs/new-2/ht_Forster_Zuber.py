import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

# Water at 1 atm, the inputs of the documented example (without Te / dPsat / q)
WATER = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
             Hvap=2.25e6, sigma=0.0588)

UNIT = dict(rhol=1.0, rhog=1.0, mul=1.0, kl=1.0, Cpl=1.0, Hvap=1.0,
            sigma=1.0, dPsat=1.0)


def group(rhol, rhog, mul, kl, Cpl, Hvap, sigma):
    # 0.00122 * kl^0.79 Cpl^0.45 rhol^0.49 / (sigma^0.5 mul^0.29 Hvap^0.24 rhog^0.24)
    num = np.power(kl, 0.79) * np.power(Cpl, 0.45) * np.power(rhol, 0.49)
    den = (np.power(sigma, 0.5) * np.power(mul, 0.29)
           * np.power(Hvap, 0.24) * np.power(rhog, 0.24))
    return 0.00122 * num / den


def test_documented_example():
    # Logarithmic hand check:
    # ln h = ln 0.00122 (-6.70890) + numerator (6.82047) - denominator (-0.40794)
    #        + 0.24 ln 4.3 (0.35007) + 0.75 ln 16795.8 (7.29666) = 8.16624
    # exp(8.16624) = 3520, agreeing with the documented 3519.9239897462644
    h = Forster_Zuber(Te=4.3, dPsat=3906 * 4.3, **WATER)
    assert h == pytest.approx(3519.9239897462644, rel=1e-10)


def test_unit_inputs_with_Te():
    # every power of 1 is 1, so h = 0.00122
    h = Forster_Zuber(Te=1.0, **UNIT)
    assert h == pytest.approx(0.00122, rel=1e-12)


def test_unit_inputs_with_q():
    # h = (0.00122 * 1 * 1)^(1/1.24)
    h = Forster_Zuber(q=1.0, **UNIT)
    assert h == pytest.approx(0.00122 ** (1 / 1.24), rel=1e-12)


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
def test_each_exponent_with_Te(name, exponent):
    kwargs = dict(UNIT, Te=1.0)
    kwargs[name] = 7.0
    # only one factor differs from 1: h = 0.00122 * 7^exponent
    expected = 0.00122 * 7.0 ** exponent
    assert Forster_Zuber(**kwargs) == pytest.approx(expected, rel=1e-12)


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
def test_each_exponent_with_q(name, exponent):
    kwargs = dict(UNIT, q=1.0)
    kwargs[name] = 7.0
    # h = (0.00122 * 7^exponent)^(1/1.24)
    expected = (0.00122 * 7.0 ** exponent) ** (1 / 1.24)
    assert Forster_Zuber(**kwargs) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Te, dPsat", [(2.0, 7500.0), (4.3, 16795.8), (15.0, 70000.0)])
def test_water_with_Te(Te, dPsat):
    # h = group * Te^0.24 * dPsat^0.75
    expected = group(**WATER) * Te ** 0.24 * dPsat ** 0.75
    h = Forster_Zuber(Te=Te, dPsat=dPsat, **WATER)
    assert h == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("q, dPsat", [(5e3, 7500.0), (2e4, 16795.8), (3e5, 70000.0)])
def test_water_with_q(q, dPsat):
    # h = (group * dPsat^0.75 * q^0.24)^(1/1.24)
    expected = (group(**WATER) * dPsat ** 0.75 * q ** 0.24) ** (1 / 1.24)
    h = Forster_Zuber(q=q, dPsat=dPsat, **WATER)
    assert h == pytest.approx(expected, rel=1e-12)


def test_q_and_Te_forms_agree():
    dPsat = 3906 * 4.3
    # q = h * Te, so feeding this flux back must recover the same h
    expected = group(**WATER) * 4.3 ** 0.24 * dPsat ** 0.75
    h = Forster_Zuber(q=expected * 4.3, dPsat=dPsat, **WATER)
    assert h == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", but Te is defined as an excess temperature, so it should be between the wall temperature (Tsat + Te) and Tsat.
# LOOKS WRONG: Hvap is described as evaluated "at P", but no P is defined or passed; the text should say at the saturation pressure or temperature of the boiling liquid.

# NOT SETTLED: both Te and q may be supplied, so which one takes precedence, or should supplying both be rejected?

# WORDING: "a evaporator" should be "an evaporator".
