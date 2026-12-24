import numpy as np
import pytest

from ht.condensation import h_kinetic

# Molar gas constant, J/mol/K. The tolerance below also admits older CODATA values.
R = 8.314462618
REL = 1e-5


def expected_h(T, P, MW, Hvap, f):
    M = MW / 1000.0  # g/mol -> kg/mol
    return (2.0 * f / (2.0 - f)
            * np.sqrt(M / (2.0 * np.pi * R * T))
            * (Hvap**2 * P * M / (R * T**2)))


def test_water_documented_inputs():
    # M = 0.01802 kg/mol
    # sqrt(M/(2*pi*R*300)) = sqrt(0.01802/15672.39) = 1.072284e-3
    # Hvap^2*P*M/(R*T^2) = 2441674^2*1e5*0.01802/(R*90000) = 1.435666e10
    # 2f/(2-f) = 2
    # h = 2 * 1.072284e-3 * 1.435666e10 = 3.078883e7
    result = h_kinetic(300, 1e5, 18.02, 2441674)
    assert result == pytest.approx(3.078883e7, rel=REL)


def test_heavier_fluid():
    # sqrt(0.1/(2*pi*R*350)) = sqrt(0.1/18284.46) = 2.33862e-3
    # (3e5)^2*5e4*0.1/(R*350^2) = 4.5e14/1018521.7 = 4.41817e8
    # h = 2 * 2.33862e-3 * 4.41817e8 = 2.0665e6
    expected = 2.0 * np.sqrt(0.1 / (2 * np.pi * R * 350)) * (
        3e5**2 * 5e4 * 0.1 / (R * 350**2))
    assert h_kinetic(350.0, 5e4, 100.0, 3e5) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T, P, MW, Hvap, f", [
    # h = 2f/(2-f) * sqrt(M/(2 pi R T)) * Hvap^2*P*M/(R T^2), M = MW/1000
    (373.15, 101325.0, 18.015, 2.257e6, 1.0),
    (300.0, 3537.0, 18.015, 2.438e6, 0.9),
    (111.7, 101325.0, 16.043, 5.1e5, 0.5),
    (630.0, 1.0e5, 200.59, 2.95e5, 0.2),
    (239.8, 2.0e5, 17.031, 1.37e6, 0.75),
])
def test_matches_equation(T, P, MW, Hvap, f):
    result = h_kinetic(T, P, MW, Hvap, f)
    assert result == pytest.approx(expected_h(T, P, MW, Hvap, f), rel=REL)


def test_default_f_is_one():
    # The signature gives f = 1.0
    args = (320.0, 1.2e4, 46.07, 9.0e5)
    assert h_kinetic(*args) == pytest.approx(h_kinetic(*args, f=1.0), rel=1e-12)


@pytest.mark.parametrize("f, expected", [
    # h = (2f/(2-f)) * 1.0722837e-3 * 1.4356658e10 = (2f/(2-f)) * 1.539442e7
    (0.5, 1.026294e7),  # 2f/(2-f) = 1/1.5 = 0.6666667
    (0.1, 1.620465e6),  # 2f/(2-f) = 0.2/1.9 = 0.1052632
])
def test_correction_factor_values(f, expected):
    result = h_kinetic(300.0, 1e5, 18.02, 2441674.0, f=f)
    assert result == pytest.approx(expected, rel=REL)


def test_linear_in_pressure():
    # h is proportional to P, so tripling P gives a ratio of 3
    base = h_kinetic(350.0, 2e4, 50.0, 1e6)
    assert h_kinetic(350.0, 6e4, 50.0, 1e6) / base == pytest.approx(3.0, rel=1e-10)


def test_quadratic_in_heat_of_vaporization():
    # h is proportional to Hvap^2, so doubling Hvap gives a ratio of 4
    base = h_kinetic(350.0, 2e4, 50.0, 1e6)
    assert h_kinetic(350.0, 2e4, 50.0, 2e6) / base == pytest.approx(4.0, rel=1e-10)


def test_molecular_weight_exponent():
    # h is proportional to M^0.5 * M = M^1.5, so 4^1.5 = 8
    base = h_kinetic(350.0, 2e4, 25.0, 1e6)
    assert h_kinetic(350.0, 2e4, 100.0, 1e6) / base == pytest.approx(8.0, rel=1e-10)


def test_temperature_exponent():
    # h is proportional to T^-0.5 * T^-2 = T^-2.5, so 2^-2.5 = 0.1767767
    base = h_kinetic(250.0, 2e4, 50.0, 1e6)
    ratio = h_kinetic(500.0, 2e4, 50.0, 1e6) / base
    assert ratio == pytest.approx(2.0**-2.5, rel=1e-10)


# LOOKS WRONG: the example says "Water at 1 bar and 300 K" is a vapor state with Hvap = 2441674 J/kg, but I would expect about 3.5 kPa at 300 K or about 373 K at 1 bar, because water at 1 bar and 300 K is liquid and Hvap at 1 bar is about 2.26e6 J/kg.
# LOOKS WRONG: the summary says this is the coefficient for condensation inside a vertical tube or tube bundle, but I would expect the interfacial (molecular-kinetic) coefficient, because the equation has no tube geometry, flow or condensate film terms.
