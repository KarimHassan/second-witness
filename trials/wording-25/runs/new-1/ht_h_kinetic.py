import numpy as np
import pytest

from ht.condensation import h_kinetic

# Molar gas constant, J/mol/K. REL also admits the rounded value 8.314.
R = 8.314462618
REL = 1e-4

# Base case: T=300 K, P=1e5 Pa, MW=18.02 g/mol, Hvap=2441674 J/kg, f=1
#   2f/(2-f) = 2
#   sqrt(0.01802/(2*pi*R*300)) = sqrt(0.01802/15672.39) = 1.072284e-3
#   2441674**2*1e5*0.01802/(R*300**2) = 1.0743113e16/748301.6 = 1.435666e10
#   h = 2*1.072284e-3*1.435666e10 = 3.078883e7
BASE = 30788829.9


def expected_h(T, P, MW, Hvap, f):
    M = MW / 1000.0  # kg/mol
    return (2.0*f/(2.0 - f)) * np.sqrt(M/(2.0*np.pi*R*T)) * (Hvap**2*P*M/(R*T**2))


def test_documented_example():
    # Arithmetic shown above for BASE
    assert h_kinetic(300, 1e5, 18.02, 2441674) == pytest.approx(BASE, rel=REL)


def test_default_f_is_one():
    assert h_kinetic(300, 1e5, 18.02, 2441674) == pytest.approx(
        h_kinetic(300, 1e5, 18.02, 2441674, f=1.0), rel=1e-12)


@pytest.mark.parametrize("f, expected", [
    (0.9, 25190860.8),  # (1.8/1.1)/2 = 9/11; BASE*9/11
    (0.5, 10262943.3),  # (1.0/1.5)/2 = 1/3; BASE/3
    (0.1, 1620464.73),  # (0.2/1.9)/2 = 1/19; BASE/19
])
def test_correction_factor(f, expected):
    assert h_kinetic(300, 1e5, 18.02, 2441674, f=f) == pytest.approx(expected, rel=REL)


def test_temperature_dependence():
    # h ~ T**-0.5 * T**-2 = T**-2.5; BASE*2**-2.5 = BASE*0.176776695 = 5442747.6
    assert h_kinetic(600, 1e5, 18.02, 2441674) == pytest.approx(5442747.6, rel=REL)


def test_pressure_dependence():
    # h ~ P; BASE*5000/1e5 = BASE/20 = 1539441.5
    assert h_kinetic(300, 5000, 18.02, 2441674) == pytest.approx(1539441.5, rel=REL)


def test_molecular_weight_dependence():
    # h ~ MW**0.5 * MW = MW**1.5; 4**1.5 = 8; BASE*8 = 246310639
    assert h_kinetic(300, 1e5, 72.08, 2441674) == pytest.approx(246310639.2, rel=REL)


def test_heat_of_vaporization_dependence():
    # h ~ Hvap**2; BASE*2**2 = 123155319.6
    assert h_kinetic(300, 1e5, 18.02, 4883348) == pytest.approx(123155319.6, rel=REL)


@pytest.mark.parametrize("T, P, MW, Hvap, f", [
    (373.15, 101325.0, 18.015, 2.2565e6, 1.0),
    (351.4, 101325.0, 46.07, 8.46e5, 0.8),
    (77.35, 101325.0, 28.014, 1.99e5, 0.95),
    (1156.0, 101325.0, 22.99, 3.9e6, 0.6),
])
def test_documented_equation_various_inputs(T, P, MW, Hvap, f):
    # Documented equation evaluated term by term in expected_h, with M = MW/1000
    assert h_kinetic(T, P, MW, Hvap, f) == pytest.approx(
        expected_h(T, P, MW, Hvap, f), rel=REL)


# LOOKS WRONG: the example is "Water at 1 bar and 300 K" as a condensing vapor, I would expect a saturated state (about 3.5 kPa at 300 K, or about 373 K at 1 bar), because water at 1 bar and 300 K is liquid and Hvap is documented as the value at P.
# LOOKS WRONG: the summary calls this the heat transfer coefficient for condensation inside a vertical tube or tube bundle, I would expect the interfacial (molecular-kinetic) resistance coefficient, because no geometry, film or flow quantity enters the equation.

# WORDING: reference [3] is listed but never cited in the text, so it should be cited where it is used or removed.
