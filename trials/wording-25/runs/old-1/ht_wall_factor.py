import numpy as np
import pytest

from ht.core import wall_factor

# Heating/cooling convention used below:
#   Temperature: the surface heats the fluid when T_wall > T.
#   Viscosity and Prandtl (liquid, as for the default coefficients): both fall
#   as temperature rises, so heating means mu_wall < mu or Pr_wall < Pr.

RTOL = 1e-12


def test_documented_example():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    # (1.2/1.1)^0.11 = exp(0.11*0.0870114) = 1.0096172
    np.testing.assert_allclose(result, 1.0096172023817749, rtol=RTOL)


def test_prandtl_heating_default_coefficient():
    result = wall_factor(Pr=1.2, Pr_wall=1.1, property_option='Prandtl')
    # (1.2/1.1)^0.11 = 1.0096172
    np.testing.assert_allclose(result, (1.2/1.1)**0.11, rtol=RTOL)


def test_prandtl_cooling_default_coefficient():
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    # (1.1/1.2)^0.25 = exp(-0.25*0.0870114) = 0.978482
    np.testing.assert_allclose(result, (1.1/1.2)**0.25, rtol=RTOL)


def test_default_property_option_is_prandtl():
    result = wall_factor(Pr=5.0, Pr_wall=2.0)
    # Heating: (5/2)^0.11 = exp(0.11*0.916291) = 1.106050
    np.testing.assert_allclose(result, 2.5**0.11, rtol=RTOL)


def test_viscosity_heating_default_coefficient():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    # (8/3)^0.11 = exp(0.11*0.980829) = 1.113927
    np.testing.assert_allclose(result, (8.0/3.0)**0.11, rtol=RTOL)


def test_viscosity_cooling_default_coefficient():
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    # (3/8)^0.25 = exp(-0.25*0.980829) = 0.782542
    np.testing.assert_allclose(result, (3.0/8.0)**0.25, rtol=RTOL)


def test_temperature_heating_default_coefficient():
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    # (300/350)^0.11 = exp(-0.11*0.154151) = 0.983186
    np.testing.assert_allclose(result, (300.0/350.0)**0.11, rtol=RTOL)


def test_temperature_cooling_default_coefficient():
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    # (350/300)^0.25 = exp(0.25*0.154151) = 1.039290
    np.testing.assert_allclose(result, (350.0/300.0)**0.25, rtol=RTOL)


def test_viscosity_custom_heating_coefficient():
    result = wall_factor(mu=4e-3, mu_wall=1e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=3.0, property_option='Viscosity')
    # (4/1)^0.5 = 2
    np.testing.assert_allclose(result, 2.0, rtol=RTOL)


def test_viscosity_custom_cooling_coefficient():
    result = wall_factor(mu=1e-3, mu_wall=4e-3, mu_heating_coeff=3.0,
                         mu_cooling_coeff=0.5, property_option='Viscosity')
    # (1/4)^0.5 = 0.5
    np.testing.assert_allclose(result, 0.5, rtol=RTOL)


def test_prandtl_custom_heating_coefficient():
    result = wall_factor(Pr=8.0, Pr_wall=1.0, Pr_heating_coeff=1.0/3.0,
                         Pr_cooling_coeff=2.0, property_option='Prandtl')
    # (8/1)^(1/3) = 2
    np.testing.assert_allclose(result, 2.0, rtol=RTOL)


def test_prandtl_custom_cooling_coefficient():
    result = wall_factor(Pr=1.0, Pr_wall=16.0, Pr_heating_coeff=2.0,
                         Pr_cooling_coeff=0.5, property_option='Prandtl')
    # (1/16)^0.5 = 0.25
    np.testing.assert_allclose(result, 0.25, rtol=RTOL)


def test_temperature_custom_heating_coefficient():
    result = wall_factor(T=200, T_wall=400, T_heating_coeff=-0.5,
                         T_cooling_coeff=3.0, property_option='Temperature')
    # (200/400)^-0.5 = sqrt(2) = 1.414214
    np.testing.assert_allclose(result, np.sqrt(2.0), rtol=RTOL)


def test_temperature_custom_cooling_coefficient():
    result = wall_factor(T=400, T_wall=200, T_heating_coeff=3.0,
                         T_cooling_coeff=2.0, property_option='Temperature')
    # (400/200)^2 = 4
    np.testing.assert_allclose(result, 4.0, rtol=RTOL)


@pytest.mark.parametrize("kwargs", [
    {"mu": 1e-3, "mu_wall": 1e-3, "property_option": "Viscosity"},
    {"Pr": 3.0, "Pr_wall": 3.0, "property_option": "Prandtl"},
    {"T": 300, "T_wall": 300, "property_option": "Temperature"},
])
def test_equal_bulk_and_wall_properties_give_unity(kwargs):
    # 1^n = 1 for either coefficient
    np.testing.assert_allclose(wall_factor(**kwargs), 1.0, rtol=RTOL)


# LOOKS WRONG: Temperature exponents default to +0.11 (heating) and +0.25 (cooling) for a turbulent liquid, but I would expect other values or signs, because (T/T_wall)^0.11 is below 1 for heating while the viscosity and Prandtl forms give above 1.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, but I would expect float, since viscosities such as 8E-4 Pa*s in the example are not integers.
# LOOKS WRONG: The task says the documentation cites the source paper, but the docstring shown has no reference, so the default exponents and their range of validity cannot be traced to a source.

# NOT SETTLED: For the Viscosity and Prandtl options with a gas, or with T and T_wall contradicting the property ratio, should heating versus cooling be decided by the temperatures or by the property values assuming liquid behaviour?
