# The docstring as shown contains no citation, so the expected values come from
# its equation and the ratios it says to substitute, not from a source paper.
import pytest

from ht.core import wall_factor


def approx(value):
    return pytest.approx(value, rel=1e-12)


def test_documented_example():
    # Pr > Pr_wall (heating): (1.2/1.1)^0.11 = exp(0.11*0.0870114) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    assert result == approx(1.0096172023817749)


def test_default_option_is_prandtl():
    # (1.2/1.1)^0.11 = 1.0096172; the mu and T ratios would give other values
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350)
    assert result == approx((1.2/1.1)**0.11)


def test_viscosity_heating_default():
    # Liquid, mu_wall < mu, so the wall is hotter (heating):
    # (8e-4/3e-4)^0.11 = (8/3)^0.11 = exp(0.11*0.980829) = 1.11393
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    assert result == approx((8.0/3.0)**0.11)


def test_viscosity_cooling_default():
    # Liquid, mu_wall > mu (cooling): (3e-4/8e-4)^0.25 = 0.375^0.25 = 0.782542
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    assert result == approx(0.375**0.25)


def test_prandtl_cooling_default():
    # Pr < Pr_wall (cooling): (1.1/1.2)^0.25 = 0.916667^0.25 = 0.978482
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    assert result == approx((1.1/1.2)**0.25)


def test_temperature_heating_default():
    # T_wall > T (heating): (300/350)^0.11 = exp(0.11*-0.154151) = 0.983186
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    assert result == approx((300.0/350.0)**0.11)


def test_temperature_cooling_default():
    # T_wall < T (cooling): (350/300)^0.25 = 1.166667^0.25 = 1.03929
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    assert result == approx((350.0/300.0)**0.25)


@pytest.mark.parametrize("mu, mu_wall, expected", [
    (4e-3, 1e-3, 2.0),    # heating: (4/1)^0.5 = 2
    (1e-3, 4e-3, 0.125),  # cooling: (1/4)^1.5 = 0.125
])
def test_viscosity_custom_coefficients(mu, mu_wall, expected):
    result = wall_factor(mu=mu, mu_wall=mu_wall, mu_heating_coeff=0.5,
                         mu_cooling_coeff=1.5, property_option='Viscosity')
    assert result == approx(expected)


@pytest.mark.parametrize("Pr, Pr_wall, expected", [
    (8.0, 2.0, 16.0),   # heating: (8/2)^2 = 16
    (2.0, 8.0, 0.015625),  # cooling: (2/8)^3 = 1/64
])
def test_prandtl_custom_coefficients(Pr, Pr_wall, expected):
    result = wall_factor(Pr=Pr, Pr_wall=Pr_wall, Pr_heating_coeff=2.0,
                         Pr_cooling_coeff=3.0, property_option='Prandtl')
    assert result == approx(expected)


@pytest.mark.parametrize("T, T_wall, expected", [
    (300, 600, 0.25),  # heating: (300/600)^2 = 0.25
    (600, 300, 8.0),   # cooling: (600/300)^3 = 8
])
def test_temperature_custom_coefficients(T, T_wall, expected):
    result = wall_factor(T=T, T_wall=T_wall, T_heating_coeff=2.0,
                         T_cooling_coeff=3.0, property_option='Temperature')
    assert result == approx(expected)


@pytest.mark.parametrize("kwargs", [
    {'mu': 1e-3, 'mu_wall': 1e-3, 'property_option': 'Viscosity'},
    {'Pr': 5.0, 'Pr_wall': 5.0, 'property_option': 'Prandtl'},
    {'T': 300, 'T_wall': 300, 'property_option': 'Temperature'},
])
def test_equal_bulk_and_wall_gives_unity(kwargs):
    # ratio = 1, and 1^n = 1 for either coefficient
    assert wall_factor(**kwargs) == approx(1.0)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are stated as turbulent-liquid defaults, but I would expect temperature-ratio exponents of their own, because heating a liquid gives a factor above 1 with the viscosity ratio and below 1 with (T/T_wall)^0.11.

# NOT SETTLED: with property_option='Viscosity', mu_wall < mu means heating for a liquid but cooling for a gas, so should the function always assume liquid behavior when choosing the coefficient?

# WORDING: mu, mu_wall, T and T_wall are annotated `int | None`, and the annotation should be `float | None`.
