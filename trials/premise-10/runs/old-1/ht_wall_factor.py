import numpy as np
import pytest

from ht.core import wall_factor


def check(result, expected):
    assert result == pytest.approx(expected, rel=1e-12)


def test_documented_example():
    # Liquid heated (Pr_wall < Pr, T_wall > T), so n = 0.11:
    # (1.2/1.1)**0.11 = exp(0.11*0.0870114) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    check(result, 1.0096172023817749)


def test_default_option_is_prandtl():
    # (4/2)**0.11 = exp(0.11*0.693147) = 1.079229
    check(wall_factor(Pr=4.0, Pr_wall=2.0), np.power(2.0, 0.11))


def test_viscosity_heating_default_coefficient():
    # mu_wall < mu: liquid heated, n = 0.11
    # (8e-4/3e-4)**0.11 = exp(0.11*0.980829) = 1.113927
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    check(result, np.power(8.0/3.0, 0.11))


def test_viscosity_cooling_default_coefficient():
    # mu_wall > mu: liquid cooled, n = 0.25
    # (3e-4/8e-4)**0.25 = 0.375**0.25 = 0.782542
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    check(result, np.power(0.375, 0.25))


def test_prandtl_heating_default_coefficient():
    # (7/3.5)**0.11 = 2**0.11 = 1.079229
    result = wall_factor(Pr=7.0, Pr_wall=3.5, property_option='Prandtl')
    check(result, np.power(2.0, 0.11))


def test_prandtl_cooling_default_coefficient():
    # (3.5/7)**0.25 = 0.5**0.25 = 0.840896
    result = wall_factor(Pr=3.5, Pr_wall=7.0, property_option='Prandtl')
    check(result, np.power(0.5, 0.25))


def test_temperature_heating_default_coefficient():
    # T_wall > T: heating, n = 0.11
    # (300/600)**0.11 = 0.5**0.11 = 0.926588
    result = wall_factor(T=300, T_wall=600, property_option='Temperature')
    check(result, np.power(0.5, 0.11))


def test_temperature_cooling_default_coefficient():
    # T_wall < T: cooling, n = 0.25
    # (600/300)**0.25 = 2**0.25 = 1.189207
    result = wall_factor(T=600, T_wall=300, property_option='Temperature')
    check(result, np.power(2.0, 0.25))


def test_viscosity_custom_heating_coefficient():
    # (2e-3/1e-3)**0.5 = sqrt(2) = 1.414214
    result = wall_factor(mu=2e-3, mu_wall=1e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=3.0, property_option='Viscosity')
    check(result, np.sqrt(2.0))


def test_viscosity_custom_cooling_coefficient():
    # (1e-3/2e-3)**0.5 = sqrt(0.5) = 0.707107
    result = wall_factor(mu=1e-3, mu_wall=2e-3, mu_heating_coeff=3.0,
                         mu_cooling_coeff=0.5, property_option='Viscosity')
    check(result, np.sqrt(0.5))


def test_prandtl_custom_heating_coefficient():
    # (9/4)**0.5 = 1.5
    result = wall_factor(Pr=9.0, Pr_wall=4.0, Pr_heating_coeff=0.5,
                         Pr_cooling_coeff=3.0, property_option='Prandtl')
    check(result, 1.5)


def test_prandtl_custom_cooling_coefficient():
    # (4/9)**0.5 = 2/3 = 0.666667
    result = wall_factor(Pr=4.0, Pr_wall=9.0, Pr_heating_coeff=3.0,
                         Pr_cooling_coeff=0.5, property_option='Prandtl')
    check(result, 2.0/3.0)


def test_temperature_custom_heating_coefficient():
    # (300/600)**(-0.5) = sqrt(2) = 1.414214
    result = wall_factor(T=300, T_wall=600, T_heating_coeff=-0.5,
                         T_cooling_coeff=3.0, property_option='Temperature')
    check(result, np.sqrt(2.0))


def test_temperature_custom_cooling_coefficient():
    # (600/300)**0.5 = sqrt(2) = 1.414214
    result = wall_factor(T=600, T_wall=300, T_heating_coeff=3.0,
                         T_cooling_coeff=0.5, property_option='Temperature')
    check(result, np.sqrt(2.0))


@pytest.mark.parametrize("kwargs", [
    {"mu": 1e-3, "mu_wall": 1e-3, "property_option": "Viscosity"},
    {"Pr": 5.0, "Pr_wall": 5.0, "property_option": "Prandtl"},
    {"T": 350, "T_wall": 350, "property_option": "Temperature"},
])
def test_equal_bulk_and_wall_properties_give_unity(kwargs):
    # ratio = 1, and 1**n = 1 for any n
    check(wall_factor(**kwargs), 1.0)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are stated as defaults, I would expect separate temperature-ratio exponents, because these repeat the liquid viscosity-ratio values and applying them to T/T_wall makes heating a liquid reduce the factor, while the viscosity option increases it.
# LOOKS WRONG: mu, mu_wall, T and T_wall are typed as int, I would expect float, because the documentation calls them floats and the example viscosities (8E-4, 3E-4) are not integers.

# NOT SETTLED: how heating versus cooling is decided for the Viscosity and Prandtl options, since a gas's viscosity rises with temperature unlike a liquid's: should it follow the property ratio (liquid behaviour) or T and T_wall when these are also given?
