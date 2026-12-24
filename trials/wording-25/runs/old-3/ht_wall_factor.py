import numpy as np
import pytest

from ht.core import wall_factor


RTOL = 1e-12


def test_documented_example():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    # (1.2/1.1)^0.11 = exp(0.11*0.0870114) = 1.0096172
    np.testing.assert_allclose(result, 1.0096172023817749, rtol=RTOL)


def test_default_option_is_prandtl():
    result = wall_factor(Pr=1.2, Pr_wall=1.1)
    # (1.2/1.1)^0.11 = 1.0096172
    np.testing.assert_allclose(result, (1.2/1.1)**0.11, rtol=RTOL)


def test_prandtl_cooling_default_coefficient():
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    # (1.1/1.2)^0.25 = exp(0.25*-0.0870114) = 0.978482
    np.testing.assert_allclose(result, (1.1/1.2)**0.25, rtol=RTOL)


def test_viscosity_liquid_heating_default_coefficient():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    # (8/3)^0.11 = exp(0.11*0.980829) = 1.11393
    np.testing.assert_allclose(result, (8e-4/3e-4)**0.11, rtol=RTOL)


def test_viscosity_liquid_cooling_default_coefficient():
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    # (3/8)^0.25 = sqrt(sqrt(0.375)) = 0.782542
    np.testing.assert_allclose(result, (3e-4/8e-4)**0.25, rtol=RTOL)


def test_temperature_heating_default_coefficient():
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    # (300/350)^0.11 = exp(0.11*-0.154151) = 0.983186
    np.testing.assert_allclose(result, (300.0/350.0)**0.11, rtol=RTOL)


def test_temperature_cooling_default_coefficient():
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    # (350/300)^0.25 = exp(0.25*0.154151) = 1.039290
    np.testing.assert_allclose(result, (350.0/300.0)**0.25, rtol=RTOL)


@pytest.mark.parametrize("Pr, Pr_wall, expected", [
    # heating: (5/2)^0.3 = exp(0.3*0.916291) = 1.316382
    (5.0, 2.0, 2.5**0.3),
    # cooling: (2/5)^0.4 = exp(0.4*-0.916291) = 0.693145
    (2.0, 5.0, 0.4**0.4),
])
def test_prandtl_custom_coefficients(Pr, Pr_wall, expected):
    result = wall_factor(Pr=Pr, Pr_wall=Pr_wall, Pr_heating_coeff=0.3,
                         Pr_cooling_coeff=0.4, property_option='Prandtl')
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("mu, mu_wall, expected", [
    # heating: (2e-3/1e-3)^0.5 = 2^0.5 = 1.414214
    (2e-3, 1e-3, 2.0**0.5),
    # cooling: (1e-3/2e-3)^0.2 = 0.5^0.2 = 0.870551
    (1e-3, 2e-3, 0.5**0.2),
])
def test_viscosity_custom_coefficients(mu, mu_wall, expected):
    result = wall_factor(mu=mu, mu_wall=mu_wall, mu_heating_coeff=0.5,
                         mu_cooling_coeff=0.2, property_option='Viscosity')
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("T, T_wall, expected", [
    # heating: (300/400)^-0.5 = 0.75^-0.5 = 1.154701
    (300.0, 400.0, 0.75**-0.5),
    # cooling: (400/300)^-0.2 = exp(-0.2*0.287682) = 0.944088
    (400.0, 300.0, (4.0/3.0)**-0.2),
])
def test_temperature_custom_coefficients(T, T_wall, expected):
    result = wall_factor(T=T, T_wall=T_wall, T_heating_coeff=-0.5,
                         T_cooling_coeff=-0.2, property_option='Temperature')
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("kwargs", [
    # (1.5/1.5)^n = 1
    {"Pr": 1.5, "Pr_wall": 1.5, "property_option": "Prandtl"},
    # (1e-3/1e-3)^n = 1
    {"mu": 1e-3, "mu_wall": 1e-3, "property_option": "Viscosity"},
    # (320/320)^n = 1
    {"T": 320.0, "T_wall": 320.0, "property_option": "Temperature"},
])
def test_no_property_difference_gives_unity(kwargs):
    np.testing.assert_allclose(wall_factor(**kwargs), 1.0, rtol=RTOL)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are defaults for a turbulent liquid, but I would expect separate temperature-ratio exponents or no default, because these viscosity-ratio values make (T/T_wall)^n < 1 for liquid heating while (mu/mu_wall)^n > 1.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, but should be float, because viscosities such as the example's 8E-4 Pa*s are not integers.

# NOT SETTLED: heating versus cooling with the Viscosity option for gases, whose viscosity rises with temperature: should it be inferred assuming liquid behaviour (mu_wall < mu means heating), or from T and T_wall when they are given?
