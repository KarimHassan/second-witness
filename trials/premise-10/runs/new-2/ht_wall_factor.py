import numpy as np
import pytest

from ht.core import wall_factor


def check(result, expected):
    assert np.isclose(result, expected, rtol=1e-10, atol=0.0)


def test_documented_example_prandtl_heating():
    # Pr > Pr_wall (liquid being heated): (1.2/1.1)**0.11
    # = exp(0.11*0.087011377) = exp(0.009571251) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1,
                         T=300, T_wall=350, property_option='Prandtl')
    check(result, (1.2/1.1)**0.11)
    assert result == pytest.approx(1.0096172023817749, rel=1e-12)


def test_default_option_is_prandtl():
    # Same inputs as the example: (1.2/1.1)**0.11 = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1,
                         T=300, T_wall=350)
    check(result, (1.2/1.1)**0.11)


def test_prandtl_cooling():
    # Pr < Pr_wall (liquid being cooled): (1.1/1.2)**0.25
    # = exp(0.25*-0.087011377) = 0.9784820
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    check(result, (1.1/1.2)**0.25)


def test_viscosity_heating():
    # mu > mu_wall (liquid being heated): (8e-4/3e-4)**0.11
    # = (8/3)**0.11 = exp(0.11*0.980829253) = 1.1139266
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    check(result, (8.0/3.0)**0.11)


def test_viscosity_cooling():
    # mu < mu_wall (liquid being cooled): (3e-4/8e-4)**0.25
    # = 0.375**0.25 = sqrt(0.612372436) = 0.7825423
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    check(result, 0.375**0.25)


def test_temperature_heating():
    # T_wall > T (wall heats fluid): (300/350)**0.11
    # = exp(0.11*-0.154150680) = 0.9831864
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    check(result, (300.0/350.0)**0.11)


def test_temperature_cooling():
    # T_wall < T (wall cools fluid): (350/300)**0.25
    # = sqrt(sqrt(1.166666667)) = 1.0392899
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    check(result, (350.0/300.0)**0.25)


def test_custom_prandtl_heating_coefficient():
    # (4/1)**0.5 = 2
    result = wall_factor(Pr=4.0, Pr_wall=1.0, Pr_heating_coeff=0.5,
                         Pr_cooling_coeff=3.0, property_option='Prandtl')
    check(result, 2.0)


def test_custom_prandtl_cooling_coefficient():
    # (1/4)**0.5 = 0.5
    result = wall_factor(Pr=1.0, Pr_wall=4.0, Pr_heating_coeff=3.0,
                         Pr_cooling_coeff=0.5, property_option='Prandtl')
    check(result, 0.5)


def test_custom_viscosity_heating_coefficient():
    # (4e-3/1e-3)**0.5 = 4**0.5 = 2
    result = wall_factor(mu=4e-3, mu_wall=1e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=3.0, property_option='Viscosity')
    check(result, 2.0)


def test_custom_viscosity_cooling_coefficient():
    # (1e-3/4e-3)**0.5 = 0.25**0.5 = 0.5
    result = wall_factor(mu=1e-3, mu_wall=4e-3, mu_heating_coeff=3.0,
                         mu_cooling_coeff=0.5, property_option='Viscosity')
    check(result, 0.5)


def test_custom_temperature_heating_coefficient():
    # (200/800)**0.5 = 0.25**0.5 = 0.5
    result = wall_factor(T=200, T_wall=800, T_heating_coeff=0.5,
                         T_cooling_coeff=3.0, property_option='Temperature')
    check(result, 0.5)


def test_custom_temperature_cooling_coefficient():
    # (800/200)**0.5 = 4**0.5 = 2
    result = wall_factor(T=800, T_wall=200, T_heating_coeff=3.0,
                         T_cooling_coeff=0.5, property_option='Temperature')
    check(result, 2.0)


@pytest.mark.parametrize("kwargs", [
    # each ratio is 1, and 1**n = 1
    dict(mu=1e-3, mu_wall=1e-3, property_option='Viscosity'),
    dict(Pr=5.0, Pr_wall=5.0, property_option='Prandtl'),
    dict(T=300, T_wall=300, property_option='Temperature'),
])
def test_equal_properties_give_unity(kwargs):
    check(wall_factor(**kwargs), 1.0)

# LOOKS WRONG: the default T coefficients are 0.11 heating and 0.25 cooling for (T/T_wall)^n; I would expect separate temperature-ratio exponents, because these liquid values give a factor below 1 on heating, opposite to the viscosity and Prandtl options for a heated liquid.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int; I would expect float, because viscosities such as 8E-4 Pa*s and temperatures in K are real numbers.
# NOT SETTLED: heating versus cooling for the Viscosity and Prandtl options: should it be decided by the property ratio or by T and T_wall when both are given and disagree (as for gas viscosity)?
