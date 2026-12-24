import numpy as np
import pytest

from ht.core import wall_factor

RTOL = 1e-12


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0.0)


def test_documented_example():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option="Prandtl")
    check(result, 1.0096172023817749)  # (1.2/1.1)**0.11, heating
    check(result, (1.2 / 1.1) ** 0.11)  # (Pr/Pr_wall)**n_heating


def test_default_option_is_prandtl():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350)
    check(result, (1.2 / 1.1) ** 0.11)  # (1.2/1.1)**0.11


def test_prandtl_heating_liquid():
    result = wall_factor(Pr=7.0, Pr_wall=3.0, property_option="Prandtl")
    check(result, (7.0 / 3.0) ** 0.11)  # liquid heated: Pr_wall < Pr, n = 0.11


def test_prandtl_cooling_liquid():
    result = wall_factor(Pr=3.0, Pr_wall=7.0, property_option="Prandtl")
    check(result, (3.0 / 7.0) ** 0.25)  # liquid cooled: Pr_wall > Pr, n = 0.25


def test_viscosity_heating_liquid():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option="Viscosity")
    check(result, (8.0 / 3.0) ** 0.11)  # (8e-4/3e-4)**0.11


def test_viscosity_cooling_liquid():
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option="Viscosity")
    check(result, (3.0 / 8.0) ** 0.25)  # (3e-4/8e-4)**0.25


def test_temperature_heating():
    result = wall_factor(T=300, T_wall=350, property_option="Temperature")
    check(result, (6.0 / 7.0) ** 0.11)  # (T/T_wall)**n = (300/350)**0.11


def test_temperature_cooling():
    result = wall_factor(T=350, T_wall=300, property_option="Temperature")
    check(result, (7.0 / 6.0) ** 0.25)  # (350/300)**0.25


def test_temperature_non_integer_values():
    result = wall_factor(T=300.5, T_wall=350.25, property_option="Temperature")
    check(result, (300.5 / 350.25) ** 0.11)  # (T/T_wall)**0.11, heating


@pytest.mark.parametrize("kwargs, expected", [
    # (8e-4/3e-4)**0.3, mu heating coefficient
    (dict(mu=8e-4, mu_wall=3e-4, mu_heating_coeff=0.3, mu_cooling_coeff=0.7,
          property_option="Viscosity"), (8.0 / 3.0) ** 0.3),
    # (3e-4/8e-4)**0.7, mu cooling coefficient
    (dict(mu=3e-4, mu_wall=8e-4, mu_heating_coeff=0.3, mu_cooling_coeff=0.7,
          property_option="Viscosity"), (3.0 / 8.0) ** 0.7),
    # (7/3)**0.4, Pr heating coefficient
    (dict(Pr=7.0, Pr_wall=3.0, Pr_heating_coeff=0.4, Pr_cooling_coeff=0.6,
          property_option="Prandtl"), (7.0 / 3.0) ** 0.4),
    # (3/7)**0.6, Pr cooling coefficient
    (dict(Pr=3.0, Pr_wall=7.0, Pr_heating_coeff=0.4, Pr_cooling_coeff=0.6,
          property_option="Prandtl"), (3.0 / 7.0) ** 0.6),
    # (300/600)**0.5, T heating coefficient
    (dict(T=300, T_wall=600, T_heating_coeff=0.5, T_cooling_coeff=0.2,
          property_option="Temperature"), 0.5 ** 0.5),
    # (600/300)**0.2, T cooling coefficient
    (dict(T=600, T_wall=300, T_heating_coeff=0.5, T_cooling_coeff=0.2,
          property_option="Temperature"), 2.0 ** 0.2),
])
def test_custom_coefficients(kwargs, expected):
    check(wall_factor(**kwargs), expected)


@pytest.mark.parametrize("kwargs", [
    dict(mu=5e-4, mu_wall=5e-4, property_option="Viscosity"),  # 1**n = 1
    dict(Pr=4.0, Pr_wall=4.0, property_option="Prandtl"),  # 1**n = 1
    dict(T=320, T_wall=320, property_option="Temperature"),  # 1**n = 1
])
def test_equal_bulk_and_wall_gives_unity(kwargs):
    check(wall_factor(**kwargs), 1.0)


@pytest.mark.parametrize("option, expected", [
    ("Viscosity", (8.0 / 3.0) ** 0.11),  # (8e-4/3e-4)**0.11
    ("Prandtl", (1.2 / 1.1) ** 0.11),  # (1.2/1.1)**0.11
    ("Temperature", (300.0 / 350.0) ** 0.11),  # (300/350)**0.11
])
def test_option_selects_property(option, expected):
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option=option)
    check(result, expected)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are defaults, but I would expect gas-specific exponents (commonly about 0.5 heating and 0 cooling for turbulent flow in (T/T_wall)^n), because 0.11 and 0.25 are liquid viscosity-ratio exponents and give a factor below 1 for heating here, opposite to the viscosity option.

# NOT SETTLED: with only mu and mu_wall (or Pr and Pr_wall), is heating inferred assuming liquid behaviour, and how should gases, whose viscosity rises with temperature, or supplied T and T_wall be treated?

# WORDING: mu, mu_wall, T and T_wall are annotated as int, and should be float.
