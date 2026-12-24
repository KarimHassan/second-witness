import numpy as np
import pytest

from ht.condensation import h_kinetic

R = 8.314462618  # J/mol/K, molar gas constant


def expected_h(T, P, MW, Hvap, f=1.0):
    M = MW / 1000.0  # kg/mol
    return (2.0 * f / (2.0 - f)) * np.sqrt(M / (2.0 * np.pi * R * T)) * (Hvap**2 * P * M / (R * T**2))


def test_documented_example():
    # 2f/(2-f) = 2
    # sqrt(0.01802/(2*pi*R*300)) = sqrt(0.01802/15672.39) = 1.072283e-3
    # 2441674^2*1e5*0.01802/(R*300^2) = 1.074311e16/748301.6 = 1.435666e10
    # h = 2*1.072283e-3*1.435666e10 = 3.07888e7
    assert h_kinetic(300, 1E5, 18.02, 2441674) == pytest.approx(30788829.9, rel=1e-5)


def test_water_at_normal_boiling_point():
    # sqrt(0.018015/(2*pi*R*373.15)) = sqrt(0.018015/19493.84) = 9.61321e-4
    # 2256400^2*101325*0.018015/(R*373.15^2) = 9.29358e15/1157713 = 8.02753e9
    # h = 2*9.61321e-4*8.02753e9 = 1.54341e7
    result = h_kinetic(373.15, 101325, 18.015, 2256400)
    assert result == pytest.approx(1.54341e7, rel=1e-4)
    assert result == pytest.approx(expected_h(373.15, 101325, 18.015, 2256400), rel=1e-5)


def test_other_fluid_with_correction_factor():
    # 2*0.8/(2-0.8) = 4/3
    # sqrt(0.046/(2*pi*R*250)) = sqrt(0.046/13060.33) = 1.876729e-3
    # 8e5^2*2e5*0.046/(R*250^2) = 5.888e15/519653.9 = 1.133062e10
    # h = 4/3*1.876729e-3*1.133062e10 = 2.83527e7
    result = h_kinetic(250.0, 2e5, 46.0, 8e5, f=0.8)
    assert result == pytest.approx(2.83527e7, rel=1e-4)
    assert result == pytest.approx(expected_h(250.0, 2e5, 46.0, 8e5, f=0.8), rel=1e-5)


def test_default_correction_factor_is_one():
    assert h_kinetic(350.0, 5e4, 30.0, 1e6) == pytest.approx(
        h_kinetic(350.0, 5e4, 30.0, 1e6, f=1.0), rel=1e-12)


@pytest.mark.parametrize("f, ratio", [
    (0.5, 1.0 / 3.0),   # (1/1.5)/2 = 1/3
    (0.1, 1.0 / 19.0),  # (0.2/1.9)/2 = 1/19
    (0.8, 2.0 / 3.0),   # (1.6/1.2)/2 = 2/3
])
def test_correction_factor_dependence(f, ratio):
    base = h_kinetic(320.0, 1e4, 18.015, 2.39e6, f=1.0)
    assert h_kinetic(320.0, 1e4, 18.015, 2.39e6, f=f) == pytest.approx(ratio * base, rel=1e-10)


def test_linear_in_pressure():
    # h ~ P, so tripling P triples h
    base = h_kinetic(320.0, 1e4, 18.015, 2.39e6)
    assert h_kinetic(320.0, 3e4, 18.015, 2.39e6) == pytest.approx(3.0 * base, rel=1e-10)


def test_quadratic_in_heat_of_vaporization():
    # h ~ Hvap^2, so doubling Hvap gives 4x
    base = h_kinetic(320.0, 1e4, 18.015, 1e6)
    assert h_kinetic(320.0, 1e4, 18.015, 2e6) == pytest.approx(4.0 * base, rel=1e-10)


def test_molecular_weight_exponent():
    # h ~ MW^0.5 * MW = MW^1.5, so 4x MW gives 8x
    base = h_kinetic(320.0, 1e4, 20.0, 1e6)
    assert h_kinetic(320.0, 1e4, 80.0, 1e6) == pytest.approx(8.0 * base, rel=1e-10)


def test_temperature_exponent():
    # h ~ T^-0.5 * T^-2 = T^-2.5, so doubling T gives 2^-2.5
    base = h_kinetic(200.0, 1e4, 50.0, 1e6)
    assert h_kinetic(400.0, 1e4, 50.0, 1e6) == pytest.approx(base * 2.0**-2.5, rel=1e-10)


@pytest.mark.parametrize("T, P, MW, Hvap, f", [
    (150.0, 1e3, 16.04, 5.1e5, 1.0),
    (500.0, 1e6, 92.14, 2.5e5, 0.9),
    (1000.0, 1e5, 22.99, 4.0e6, 0.3),
])
def test_matches_documented_equation(T, P, MW, Hvap, f):
    assert h_kinetic(T, P, MW, Hvap, f) == pytest.approx(expected_h(T, P, MW, Hvap, f), rel=1e-5)


# LOOKS WRONG: the example is "water at 1 bar and 300 K" with Hvap=2441674 J/kg "at P", I would expect a vapor state near saturation (about 3.5 kPa at 300 K, or about 373 K and 2.26e6 J/kg at 1 bar), because water at 300 K and 1 bar is liquid and that Hvap does not correspond to 1 bar.
