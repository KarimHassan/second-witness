import numpy as np
import pytest

from ht.core import wall_factor


REL = 1e-12


def test_documented_example():
    # Liquid Pr falls toward a hotter wall, so this is heating:
    # (1.2/1.1)**0.11 = exp(0.11*ln(1.0909091)) = exp(0.0095713) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    assert result == pytest.approx(1.0096172023817749, rel=REL)


def test_default_option_is_prandtl_heating():
    # Pr > Pr_wall: heating, (5.0/3.0)**0.11
    expected = np.power(5.0/3.0, 0.11)
    assert wall_factor(Pr=5.0, Pr_wall=3.0) == pytest.approx(expected, rel=REL)


def test_prandtl_cooling_default():
    # Pr < Pr_wall: cooling, (3.0/5.0)**0.25
    expected = np.power(3.0/5.0, 0.25)
    result = wall_factor(Pr=3.0, Pr_wall=5.0, property_option='Prandtl')
    assert result == pytest.approx(expected, rel=REL)


def test_viscosity_heating_default():
    # Liquid with mu_wall < mu: heating, (8e-4/3e-4)**0.11 = (8/3)**0.11
    expected = np.power(8.0/3.0, 0.11)
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    assert result == pytest.approx(expected, rel=REL)


def test_viscosity_cooling_default():
    # Liquid with mu_wall > mu: cooling, (3e-4/8e-4)**0.25 = 0.375**0.25
    expected = np.power(0.375, 0.25)
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    assert result == pytest.approx(expected, rel=REL)


def test_temperature_heating_default():
    # T_wall > T: heating, (300/350)**0.11
    expected = np.power(300.0/350.0, 0.11)
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    assert result == pytest.approx(expected, rel=REL)


def test_temperature_cooling_default():
    # T_wall < T: cooling, (350/300)**0.25
    expected = np.power(350.0/300.0, 0.25)
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    assert result == pytest.approx(expected, rel=REL)


def test_viscosity_custom_heating_coefficient():
    # heating: (2e-3/1e-3)**0.5 = 2**0.5
    result = wall_factor(mu=2e-3, mu_wall=1e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=0.9, property_option='Viscosity')
    assert result == pytest.approx(np.sqrt(2.0), rel=REL)


def test_viscosity_custom_cooling_coefficient():
    # cooling: (1e-3/2e-3)**0.9 = 0.5**0.9
    result = wall_factor(mu=1e-3, mu_wall=2e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=0.9, property_option='Viscosity')
    assert result == pytest.approx(np.power(0.5, 0.9), rel=REL)


def test_prandtl_custom_heating_coefficient():
    # heating: (8/2)**0.5 = 2
    result = wall_factor(Pr=8.0, Pr_wall=2.0, Pr_heating_coeff=0.5,
                         Pr_cooling_coeff=0.9, property_option='Prandtl')
    assert result == pytest.approx(2.0, rel=REL)


def test_prandtl_custom_cooling_coefficient():
    # cooling: (2/8)**0.9 = 0.25**0.9
    result = wall_factor(Pr=2.0, Pr_wall=8.0, Pr_heating_coeff=0.5,
                         Pr_cooling_coeff=0.9, property_option='Prandtl')
    assert result == pytest.approx(np.power(0.25, 0.9), rel=REL)


def test_temperature_custom_heating_coefficient():
    # heating: (300/600)**0.5 = 0.5**0.5
    result = wall_factor(T=300, T_wall=600, T_heating_coeff=0.5,
                         T_cooling_coeff=0.9, property_option='Temperature')
    assert result == pytest.approx(np.sqrt(0.5), rel=REL)


def test_temperature_custom_cooling_coefficient():
    # cooling: (600/300)**0.9 = 2**0.9
    result = wall_factor(T=600, T_wall=300, T_heating_coeff=0.5,
                         T_cooling_coeff=0.9, property_option='Temperature')
    assert result == pytest.approx(np.power(2.0, 0.9), rel=REL)


def test_temperature_non_integer_values():
    # heating: (300.5/350.25)**0.11
    expected = np.power(300.5/350.25, 0.11)
    result = wall_factor(T=300.5, T_wall=350.25, property_option='Temperature')
    assert result == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize("kwargs", [
    {"mu": 1e-3, "mu_wall": 1e-3, "property_option": "Viscosity"},
    {"Pr": 4.0, "Pr_wall": 4.0, "property_option": "Prandtl"},
    {"T": 320.0, "T_wall": 320.0, "property_option": "Temperature"},
])
def test_equal_bulk_and_wall_gives_unity(kwargs):
    # (x/x)**n = 1 for any n
    assert wall_factor(**kwargs) == pytest.approx(1.0, rel=REL)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are defaults described as for turbulent liquids, I would expect separate gas exponents or no default, because temperature-ratio corrections are used for gases and 0.11/0.25 are liquid viscosity-ratio exponents.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated int in the signature, I would expect float, because the documentation says float and viscosities such as 8E-4 Pa*s are not integers.

# NOT SETTLED: heating versus cooling for gases with 'Viscosity', where mu_wall > mu means heating, unlike liquids: should direction always follow the liquid convention, or use T and T_wall when they are supplied?
