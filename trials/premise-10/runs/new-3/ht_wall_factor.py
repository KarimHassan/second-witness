import numpy as np
import pytest

from ht.core import wall_factor

RTOL = 1e-12


def test_documented_example():
    # Pr_wall < Pr (heating): (1.2/1.1)^0.11 = exp(0.11*0.087011) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    np.testing.assert_allclose(result, 1.0096172023817749, rtol=RTOL)


def test_default_option_is_prandtl():
    # (1.2/1.1)^0.11 = 1.0096172
    result = wall_factor(Pr=1.2, Pr_wall=1.1)
    np.testing.assert_allclose(result, (1.2/1.1)**0.11, rtol=RTOL)


def test_prandtl_cooling():
    # Pr_wall > Pr (liquid cooled): (1.1/1.2)^0.25 = exp(-0.021753) = 0.978482
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    np.testing.assert_allclose(result, (1.1/1.2)**0.25, rtol=RTOL)


def test_viscosity_heating():
    # mu_wall < mu (liquid heated): (8e-4/3e-4)^0.11 = (8/3)^0.11 = 1.113927
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    np.testing.assert_allclose(result, (8.0/3.0)**0.11, rtol=RTOL)


def test_viscosity_cooling():
    # mu_wall > mu (liquid cooled): (3e-4/8e-4)^0.25 = 0.375^0.25 = 0.782542
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    np.testing.assert_allclose(result, 0.375**0.25, rtol=RTOL)


def test_temperature_heating():
    # T_wall > T (heating): (300/350)^0.11 = exp(-0.016957) = 0.983186
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    np.testing.assert_allclose(result, (300.0/350.0)**0.11, rtol=RTOL)


def test_temperature_cooling():
    # T_wall < T (cooling): (350/300)^0.25 = exp(0.038538) = 1.039290
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    np.testing.assert_allclose(result, (350.0/300.0)**0.25, rtol=RTOL)


@pytest.mark.parametrize("kwargs, expected", [
    # heating: (8/3)^0.5 = 1.632993
    (dict(mu=8e-4, mu_wall=3e-4, mu_heating_coeff=0.5, mu_cooling_coeff=0.9,
          property_option='Viscosity'), 1.6329931618554521),
    # cooling: (3/8)^0.5 = 0.612372
    (dict(mu=3e-4, mu_wall=8e-4, mu_heating_coeff=0.9, mu_cooling_coeff=0.5,
          property_option='Viscosity'), 0.6123724356957945),
    # heating: (1.2/1.1)^0.5 = 1.044466
    (dict(Pr=1.2, Pr_wall=1.1, Pr_heating_coeff=0.5, Pr_cooling_coeff=0.9,
          property_option='Prandtl'), np.sqrt(1.2/1.1)),
    # cooling: (1.1/1.2)^0.5 = 0.957427
    (dict(Pr=1.1, Pr_wall=1.2, Pr_heating_coeff=0.9, Pr_cooling_coeff=0.5,
          property_option='Prandtl'), np.sqrt(1.1/1.2)),
    # heating: (300/350)^-0.5 = (7/6)^0.5 = 1.080123
    (dict(T=300, T_wall=350, T_heating_coeff=-0.5, T_cooling_coeff=0.0,
          property_option='Temperature'), np.sqrt(7.0/6.0)),
    # cooling: (350/300)^0 = 1
    (dict(T=350, T_wall=300, T_heating_coeff=-0.5, T_cooling_coeff=0.0,
          property_option='Temperature'), 1.0),
])
def test_custom_coefficients(kwargs, expected):
    np.testing.assert_allclose(wall_factor(**kwargs), expected, rtol=RTOL)


@pytest.mark.parametrize("kwargs", [
    # (x/x)^n = 1 for any exponent n
    dict(mu=5e-4, mu_wall=5e-4, property_option='Viscosity'),
    dict(Pr=3.0, Pr_wall=3.0, property_option='Prandtl'),
    dict(T=320, T_wall=320, property_option='Temperature'),
])
def test_equal_properties_give_unity(kwargs):
    np.testing.assert_allclose(wall_factor(**kwargs), 1.0, rtol=RTOL)


# LOOKS WRONG: the temperature defaults are 0.11 (heating) and 0.25 (cooling), but I would expect gas values such as -0.5 and 0 in (T_wall/T)^n (Kays and Crawford), because temperature-ratio corrections are used for gases and 0.11/0.25 are liquid viscosity-ratio exponents.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, but I would expect float, because viscosities such as 8E-4 Pa*s are not integers.

# NOT SETTLED: how heating is told from cooling with 'Viscosity' or 'Prandtl' for a gas, whose viscosity rises with temperature unlike a liquid's: should the direction come from the property pair (assuming a liquid) or from T and T_wall when these are given?
