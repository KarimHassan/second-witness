import numpy as np
import pytest

from ht.condensation import h_kinetic

R = 8.314462618  # J/mol/K
REL = 1e-5  # allows for older CODATA values of R

# Base state: T=300 K, P=1e5 Pa, MW=18.02 g/mol, Hvap=2441674 J/kg, f=1
# 2f/(2-f) = 2
# sqrt(0.01802/(2*pi*8.314462618*300)) = sqrt(0.01802/15672.39) = 1.07228e-3
# 2441674**2*1e5*0.01802/(8.314462618*300**2) = 1.43567e10
# h = 2*1.07228e-3*1.43567e10 = 3.0789e7, matching the documented 30788829.908851154
BASE = 30788829.908851154


def equation(T, P, MW, Hvap, f=1.0):
    M = MW / 1000.0  # kg/mol
    return 2*f/(2 - f) * np.sqrt(M/(2*np.pi*R*T)) * Hvap**2*P*M/(R*T**2)


def test_documented_example():
    assert h_kinetic(300, 1E5, 18.02, 2441674) == pytest.approx(BASE, rel=REL)


def test_default_f_is_one():
    assert h_kinetic(300, 1E5, 18.02, 2441674) == pytest.approx(
        h_kinetic(300, 1E5, 18.02, 2441674, f=1.0), rel=1e-12)


@pytest.mark.parametrize("f, expected", [
    (0.8, 20525886.605900769),  # (1.6/1.2)/2 = 2/3; BASE*2/3
    (0.5, 10262943.302950385),  # (1/1.5)/2 = 1/3; BASE/3
    (0.1, 1620464.732044797),   # (0.2/1.9)/2 = 1/19; BASE/19
])
def test_correction_factor(f, expected):
    assert h_kinetic(300, 1E5, 18.02, 2441674, f=f) == pytest.approx(expected, rel=REL)


def test_pressure_doubled():
    # h is proportional to P: 2*BASE
    expected = 61577659.817702308
    assert h_kinetic(300, 2E5, 18.02, 2441674) == pytest.approx(expected, rel=REL)


def test_heat_of_vaporization_doubled():
    # h is proportional to Hvap**2: 4*BASE
    expected = 123155319.635404616
    assert h_kinetic(300, 1E5, 18.02, 4883348) == pytest.approx(expected, rel=REL)


def test_molecular_weight_doubled():
    # h is proportional to MW**1.5: BASE*2**1.5 = BASE*2.8284271247
    expected = 87083961.65
    assert h_kinetic(300, 1E5, 36.04, 2441674) == pytest.approx(expected, rel=REL)


def test_temperature_doubled():
    # h is proportional to T**-2.5: BASE*2**-2.5 = BASE*0.1767766953
    expected = 5442747.60
    assert h_kinetic(600, 1E5, 18.02, 2441674) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("T, P, MW, Hvap, f", [
    (373.15, 101325.0, 18.015, 2257000.0, 1.0),  # steam
    (351.4, 101325.0, 46.07, 846000.0, 0.9),     # ethanol
    (239.8, 101325.0, 17.03, 1370000.0, 0.6),    # ammonia
    (630.0, 1.0E5, 200.59, 295000.0, 0.3),       # mercury
    (300.0, 3536.0, 18.015, 2437000.0, 0.04),    # low-pressure water
])
def test_matches_documented_equation(T, P, MW, Hvap, f):
    # (2f/(2-f)) * sqrt(MW/(1000*2*pi*R*T)) * Hvap**2*P*MW/(1000*R*T**2)
    expected = equation(T, P, MW, Hvap, f)
    assert h_kinetic(T, P, MW, Hvap, f=f) == pytest.approx(expected, rel=REL)


# LOOKS WRONG: the example is "water at 1 bar and 300 K" with Hvap=2441674 J/kg, but I would expect a saturated vapor state (about 3.5 kPa at 300 K, or about 373 K at 1 bar), because water at 300 K and 1 bar is liquid and Hvap is defined "at P" (about 2.26e6 J/kg at 1 bar).
# LOOKS WRONG: f is called "quite close to one", but I would expect it to be described as a condensation (accommodation) coefficient with widely scattered reported values, often far below one for water, because h depends strongly on it through 2f/(2-f).

# WORDING: reference [3] is listed but never cited in the text, and it should be cited where it is used or removed.
