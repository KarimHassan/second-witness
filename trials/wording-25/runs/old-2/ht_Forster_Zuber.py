import numpy as np
import pytest

from ht.boiling_nucleic import Forster_Zuber

# With every property equal to 1, the bracketed group and dPsat**0.75 equal 1.
UNIT = dict(rhol=1.0, rhog=1.0, mul=1.0, kl=1.0, Cpl=1.0, Hvap=1.0,
            sigma=1.0, dPsat=1.0)

# Water at 1 atm, from the documented example.
WATER = dict(rhol=958.0, rhog=0.597, mul=0.275e-3, kl=0.688, Cpl=4180.0,
             Hvap=2.25e6, sigma=0.0588, dPsat=3906 * 4.3)


def expected_from_te(p, Te):
    group = (p["kl"]**0.79 * p["Cpl"]**0.45 * p["rhol"]**0.49
             / (p["sigma"]**0.5 * p["mul"]**0.29 * p["Hvap"]**0.24
                * p["rhog"]**0.24))
    return 0.00122 * group * Te**0.24 * p["dPsat"]**0.75


def expected_from_q(p, q):
    # Te**0.24 is replaced by q**0.24 and the result raised to 1/1.24.
    return expected_from_te(p, q)**(1 / 1.24)


def test_unit_properties_with_te():
    # h = 0.00122 * 1 * 1**0.24 * 1**0.75 = 0.00122
    assert Forster_Zuber(Te=1.0, **UNIT) == pytest.approx(0.00122, rel=1e-12)


def test_unit_properties_with_q():
    # h = (0.00122 * 1)**(1/1.24), since q**0.24 = 1
    expected = 0.00122**(1 / 1.24)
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
])
def test_each_property_exponent_with_te(name, exponent):
    props = dict(UNIT)
    props[name] = 16.0
    # h = 0.00122 * 16**exponent; all other factors are 1
    expected = 0.00122 * 16.0**exponent
    assert Forster_Zuber(Te=1.0, **props) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name, exponent", [
    ("kl", 0.79),
    ("Cpl", 0.45),
    ("rhol", 0.49),
    ("sigma", -0.5),
    ("mul", -0.29),
    ("Hvap", -0.24),
    ("rhog", -0.24),
    ("dPsat", 0.75),
])
def test_each_property_exponent_with_q(name, exponent):
    props = dict(UNIT)
    props[name] = 16.0
    # h = (0.00122 * 16**exponent)**(1/1.24); all other factors are 1
    expected = (0.00122 * 16.0**exponent)**(1 / 1.24)
    assert Forster_Zuber(q=1.0, **props) == pytest.approx(expected, rel=1e-12)


def test_te_exponent():
    # h = 0.00122 * 16**0.24
    expected = 0.00122 * 16.0**0.24
    assert Forster_Zuber(Te=16.0, **UNIT) == pytest.approx(expected, rel=1e-12)


def test_q_exponent():
    # h = (0.00122 * 16**0.24)**(1/1.24)
    expected = (0.00122 * 16.0**0.24)**(1 / 1.24)
    assert Forster_Zuber(q=16.0, **UNIT) == pytest.approx(expected, rel=1e-12)


def test_documented_water_example():
    # ln h = ln(0.00122) + 7.22838 (property group) + 0.35007 (Te**0.24)
    #        + 7.29666 (dPsat**0.75) = 8.16621, so h is about 3520 W/m^2/K
    result = Forster_Zuber(Te=4.3, **WATER)
    assert result == pytest.approx(3519.9239897462644, rel=1e-10)


@pytest.mark.parametrize("Te", [0.5, 4.3, 12.0, 30.0])
def test_water_with_te_matches_equation(Te):
    # h = 0.00122 * group * Te**0.24 * dPsat**0.75
    expected = expected_from_te(WATER, Te)
    assert Forster_Zuber(Te=Te, **WATER) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("q", [1e3, 1.5e4, 2e5, 8e5])
def test_water_with_q_matches_equation(q):
    # h = (0.00122 * group * dPsat**0.75 * q**0.24)**(1/1.24)
    expected = expected_from_q(WATER, q)
    assert Forster_Zuber(q=q, **WATER) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Te", [1.0, 4.3, 20.0])
def test_q_and_te_forms_are_consistent(Te):
    # q = h*Te, so the q form must return the same h as the Te form
    h = Forster_Zuber(Te=Te, **WATER)
    assert Forster_Zuber(q=h * Te, **WATER) == pytest.approx(h, rel=1e-12)


def test_array_of_expected_ratios_for_te():
    # h(Te)/h(1 K) = Te**0.24 at fixed dPsat
    Te = np.array([2.0, 5.0, 10.0])
    base = Forster_Zuber(Te=1.0, **WATER)
    ratios = np.array([Forster_Zuber(Te=float(t), **WATER) / base for t in Te])
    np.testing.assert_allclose(ratios, Te**0.24, rtol=1e-12)


# LOOKS WRONG: dPsat is described as the saturation pressure difference "at Te and T", I would expect "at Tsat + Te and at Tsat", because Te is an excess temperature and not an absolute one.

# NOT SETTLED: both Te and q may be supplied and need not agree through q = h*Te; which should take precedence, or should this be rejected?
