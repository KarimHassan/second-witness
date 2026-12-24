import numpy as np
import pytest

from ht.core import wall_factor

# Convention: factor = (bulk property / wall property) ** n.
# n is the heating coefficient when the wall heats the fluid (T_wall > T).
# For a liquid, heating means mu > mu_wall and Pr > Pr_wall.
# The docstring as supplied names no paper, so nothing here was checked against a source.

REL = 1e-12


def test_documented_example():
    # Pr > Pr_wall, so heating: (1.2/1.1)**0.11
    # = exp(0.11*ln(1.0909091)) = exp(0.0095712) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option="Prandtl")
    assert result == pytest.approx(1.0096172023817749, rel=REL)


def test_default_option_is_prandtl():
    # (6/3)**0.11 = 2**0.11 = 1.0792282
    assert wall_factor(Pr=6.0, Pr_wall=3.0) == pytest.approx(2.0**0.11, rel=REL)


def test_prandtl_heating_default_coefficient():
    # (6/3)**0.11 = 2**0.11 = 1.0792282
    result = wall_factor(Pr=6.0, Pr_wall=3.0, property_option="Prandtl")
    assert result == pytest.approx(2.0**0.11, rel=REL)


def test_prandtl_cooling_default_coefficient():
    # (3/6)**0.25 = 0.5**0.25 = 0.8408964
    result = wall_factor(Pr=3.0, Pr_wall=6.0, property_option="Prandtl")
    assert result == pytest.approx(0.5**0.25, rel=REL)


def test_viscosity_heating_default_coefficient():
    # (8e-4/4e-4)**0.11 = 2**0.11 = 1.0792282
    result = wall_factor(mu=8e-4, mu_wall=4e-4, property_option="Viscosity")
    assert result == pytest.approx(2.0**0.11, rel=REL)


def test_viscosity_cooling_default_coefficient():
    # (4e-4/8e-4)**0.25 = 0.5**0.25 = 0.8408964
    result = wall_factor(mu=4e-4, mu_wall=8e-4, property_option="Viscosity")
    assert result == pytest.approx(0.5**0.25, rel=REL)


def test_temperature_heating_default_coefficient():
    # T_wall > T, heating: (300/600)**0.11 = 0.5**0.11 = 0.9265881
    result = wall_factor(T=300.0, T_wall=600.0, property_option="Temperature")
    assert result == pytest.approx(0.5**0.11, rel=REL)


def test_temperature_cooling_default_coefficient():
    # T_wall < T, cooling: (600/300)**0.25 = 2**0.25 = 1.1892071
    result = wall_factor(T=600.0, T_wall=300.0, property_option="Temperature")
    assert result == pytest.approx(2.0**0.25, rel=REL)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # heating: (8/2)**0.5 = 2
        (dict(mu=8e-4, mu_wall=2e-4, mu_heating_coeff=0.5,
              mu_cooling_coeff=2.0, property_option="Viscosity"), 2.0),
        # cooling: (2/8)**2 = 0.0625
        (dict(mu=2e-4, mu_wall=8e-4, mu_heating_coeff=0.5,
              mu_cooling_coeff=2.0, property_option="Viscosity"), 0.0625),
        # heating: (8/2)**0.5 = 2
        (dict(Pr=8.0, Pr_wall=2.0, Pr_heating_coeff=0.5,
              Pr_cooling_coeff=2.0, property_option="Prandtl"), 2.0),
        # cooling: (2/8)**2 = 0.0625
        (dict(Pr=2.0, Pr_wall=8.0, Pr_heating_coeff=0.5,
              Pr_cooling_coeff=2.0, property_option="Prandtl"), 0.0625),
        # heating: (200/800)**0.5 = 0.5
        (dict(T=200.0, T_wall=800.0, T_heating_coeff=0.5,
              T_cooling_coeff=2.0, property_option="Temperature"), 0.5),
        # cooling: (800/200)**2 = 16
        (dict(T=800.0, T_wall=200.0, T_heating_coeff=0.5,
              T_cooling_coeff=2.0, property_option="Temperature"), 16.0),
    ],
)
def test_custom_coefficients(kwargs, expected):
    assert wall_factor(**kwargs) == pytest.approx(expected, rel=REL)


@pytest.mark.parametrize(
    "kwargs",
    [
        # ratio = 1, and 1**n = 1
        dict(mu=5e-4, mu_wall=5e-4, property_option="Viscosity"),
        dict(Pr=4.0, Pr_wall=4.0, property_option="Prandtl"),
        dict(T=350.0, T_wall=350.0, property_option="Temperature"),
    ],
)
def test_equal_bulk_and_wall_gives_unity(kwargs):
    assert wall_factor(**kwargs) == pytest.approx(1.0, rel=REL)


def test_only_selected_property_is_used():
    # Viscosity selected: (8e-4/4e-4)**0.11 = 2**0.11; Pr values must not enter
    result = wall_factor(mu=8e-4, mu_wall=4e-4, Pr=7.0, Pr_wall=5.0,
                         property_option="Viscosity")
    assert result == pytest.approx(np.power(2.0, 0.11), rel=REL)


# LOOKS WRONG: the temperature option defaults to 0.11 and 0.25, described as turbulent-liquid values; I would expect gas-specific exponents or no default, since temperature-ratio corrections are normally used for gases.
# LOOKS WRONG: the text says coefficients "must be provided", but every coefficient has a default; it should say the defaults apply only to turbulent liquid heat transfer, or momentum transfer users may silently get heat transfer exponents.
# LOOKS WRONG: the only equation shown uses viscosity, while the default option is Prandtl; the Prandtl and temperature forms should be written out, since the direction of the temperature ratio is otherwise left to "substitute the property".
# LOOKS WRONG: no paper or reference appears in the documentation supplied; a source for the equation and the 0.11 and 0.25 exponents is needed to verify them.

# NOT SETTLED: how is heating or cooling decided for the viscosity and Prandtl options, especially for gases, whose viscosity rises with temperature, and does a supplied T and T_wall override the property comparison?

# WORDING: mu, mu_wall, T and T_wall are annotated `int` in the signature; they should be `float`, as the parameter descriptions say.
