import numpy as np
import pytest

from ht.core import wall_factor

# Convention used below: factor = (bulk property / wall property)**n, with n the
# heating coefficient when the surface heats the fluid and the cooling
# coefficient when it cools the fluid. For a liquid (the documented default
# case), heating means T_wall > T, so mu_wall < mu and Pr_wall < Pr.

REL = 1e-12


def test_documented_example_prandtl_heating():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    # (1.2/1.1)**0.11 = exp(0.11*0.0870113770) = exp(0.0095712515) = 1.0096172023
    assert result == pytest.approx(1.0096172023817749, rel=REL)


def test_prandtl_heating_default_coefficient():
    result = wall_factor(Pr=7.0, Pr_wall=3.0, property_option='Prandtl')
    # Pr_wall < Pr: liquid being heated, n = 0.11, so (7/3)**0.11
    assert result == pytest.approx((7.0/3.0)**0.11, rel=REL)


def test_prandtl_cooling_default_coefficient():
    result = wall_factor(Pr=3.0, Pr_wall=7.0, property_option='Prandtl')
    # Pr_wall > Pr: liquid being cooled, n = 0.25, so (3/7)**0.25
    assert result == pytest.approx((3.0/7.0)**0.25, rel=REL)


def test_default_property_option_is_prandtl():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350)
    # Signature default is the Prandtl option: (1.2/1.1)**0.11
    assert result == pytest.approx((1.2/1.1)**0.11, rel=REL)


def test_viscosity_heating_default_coefficient():
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    # Liquid being heated, n = 0.11: (8e-4/3e-4)**0.11 = (8/3)**0.11
    assert result == pytest.approx((8.0/3.0)**0.11, rel=REL)


def test_viscosity_cooling_default_coefficient():
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    # Liquid being cooled, n = 0.25: (3e-4/8e-4)**0.25 = (3/8)**0.25
    assert result == pytest.approx((3.0/8.0)**0.25, rel=REL)


def test_temperature_heating_default_coefficient():
    result = wall_factor(T=300.0, T_wall=350.0, property_option='Temperature')
    # Wall hotter than fluid: heating, n = 0.11: (300/350)**0.11
    assert result == pytest.approx((300.0/350.0)**0.11, rel=REL)


def test_temperature_cooling_default_coefficient():
    result = wall_factor(T=350.0, T_wall=300.0, property_option='Temperature')
    # Wall colder than fluid: cooling, n = 0.25: (350/300)**0.25
    assert result == pytest.approx((350.0/300.0)**0.25, rel=REL)


@pytest.mark.parametrize("Pr, Pr_wall, n", [
    (5.0, 2.0, 0.3),  # heating: (5/2)**0.3
    (2.0, 5.0, 0.7),  # cooling: (2/5)**0.7
])
def test_prandtl_custom_coefficients(Pr, Pr_wall, n):
    result = wall_factor(Pr=Pr, Pr_wall=Pr_wall, Pr_heating_coeff=0.3,
                         Pr_cooling_coeff=0.7, mu_heating_coeff=2.0,
                         mu_cooling_coeff=3.0, T_heating_coeff=4.0,
                         T_cooling_coeff=5.0, property_option='Prandtl')
    assert result == pytest.approx((Pr/Pr_wall)**n, rel=REL)


@pytest.mark.parametrize("mu, mu_wall, n", [
    (5e-3, 2e-3, 0.3),  # liquid heating: (5/2)**0.3
    (2e-3, 5e-3, 0.7),  # liquid cooling: (2/5)**0.7
])
def test_viscosity_custom_coefficients(mu, mu_wall, n):
    result = wall_factor(mu=mu, mu_wall=mu_wall, mu_heating_coeff=0.3,
                         mu_cooling_coeff=0.7, Pr_heating_coeff=2.0,
                         Pr_cooling_coeff=3.0, T_heating_coeff=4.0,
                         T_cooling_coeff=5.0, property_option='Viscosity')
    assert result == pytest.approx((mu/mu_wall)**n, rel=REL)


@pytest.mark.parametrize("T, T_wall, n", [
    (300.0, 400.0, 0.3),  # heating: (3/4)**0.3
    (400.0, 300.0, 0.7),  # cooling: (4/3)**0.7
])
def test_temperature_custom_coefficients(T, T_wall, n):
    result = wall_factor(T=T, T_wall=T_wall, T_heating_coeff=0.3,
                         T_cooling_coeff=0.7, mu_heating_coeff=2.0,
                         mu_cooling_coeff=3.0, Pr_heating_coeff=4.0,
                         Pr_cooling_coeff=5.0, property_option='Temperature')
    assert result == pytest.approx((T/T_wall)**n, rel=REL)


@pytest.mark.parametrize("kwargs", [
    {'mu': 1e-3, 'mu_wall': 1e-3, 'property_option': 'Viscosity'},
    {'Pr': 4.0, 'Pr_wall': 4.0, 'property_option': 'Prandtl'},
    {'T': 320.0, 'T_wall': 320.0, 'property_option': 'Temperature'},
])
def test_equal_bulk_and_wall_properties_give_unity(kwargs):
    # (x/x)**n = 1**n = 1 for any n
    assert wall_factor(**kwargs) == pytest.approx(1.0, rel=REL)


def test_result_depends_only_on_ratio():
    pascal_seconds = wall_factor(mu=8e-4, mu_wall=3e-4,
                                 property_option='Viscosity')
    scaled = wall_factor(mu=0.8, mu_wall=0.3, property_option='Viscosity')
    # Both ratios are 8/3, so both equal (8/3)**0.11
    assert pascal_seconds == pytest.approx((8.0/3.0)**0.11, rel=REL)
    assert scaled == pytest.approx((8.0/3.0)**0.11, rel=REL)


def test_array_of_cases_matches_equation():
    Pr = np.array([0.7, 2.0, 10.0, 100.0])
    Pr_wall = np.array([0.9, 1.5, 20.0, 40.0])
    # n = 0.25 where Pr_wall > Pr (cooling), else 0.11 (heating)
    n = np.array([0.25, 0.11, 0.25, 0.11])
    expected = (Pr/Pr_wall)**n
    result = [wall_factor(Pr=float(a), Pr_wall=float(b)) for a, b in zip(Pr, Pr_wall)]
    np.testing.assert_allclose(result, expected, rtol=REL)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are offered as temperature-ratio defaults, I would expect separate temperature exponents or none, because 0.11/0.25 are Petukhov-type liquid viscosity-ratio exponents and a (T/T_wall)^n correction is normally a gas correlation with different values.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, I would expect float, because viscosities such as 8E-4 Pa*s in the documented example are not integers.

# NOT SETTLED: heating versus cooling under the 'Viscosity' option for a gas, whose viscosity rises with temperature: should mu_wall > mu be treated as cooling (the liquid convention) or as heating, particularly when T and T_wall are also supplied?
