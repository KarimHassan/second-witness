import numpy as np
import pytest

from ht.core import wall_factor


RTOL = 1e-12


def test_documented_example():
    # Pr > Pr_wall (liquid being heated): (1.2/1.1)^0.11 = exp(0.11*0.0870114) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    assert result == pytest.approx(1.0096172023817749, rel=RTOL)


def test_default_option_is_prandtl():
    # (1.2/1.1)^0.11 = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300, T_wall=350)
    assert result == pytest.approx((1.2 / 1.1) ** 0.11, rel=RTOL)


def test_prandtl_heating_default_coefficient():
    # (7.0/3.0)^0.11 = exp(0.11*0.847298) = 1.097672
    result = wall_factor(Pr=7.0, Pr_wall=3.0, property_option='Prandtl')
    assert result == pytest.approx(np.exp(0.11 * np.log(7.0 / 3.0)), rel=RTOL)


def test_prandtl_cooling_default_coefficient():
    # (1.1/1.2)^0.25 = exp(0.25*-0.0870114) = 0.978482
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    assert result == pytest.approx((1.1 / 1.2) ** 0.25, rel=RTOL)


def test_viscosity_heating_default_coefficient():
    # liquid heated, mu_wall < mu: (8/3)^0.11 = exp(0.11*0.980829) = 1.113928
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    assert result == pytest.approx((8.0 / 3.0) ** 0.11, rel=RTOL)


def test_viscosity_cooling_default_coefficient():
    # liquid cooled, mu_wall > mu: (3/8)^0.25 = sqrt(sqrt(0.375)) = 0.782542
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    assert result == pytest.approx(np.sqrt(np.sqrt(0.375)), rel=RTOL)


def test_temperature_heating_default_coefficient():
    # T_wall > T: (300/350)^0.11 = exp(0.11*-0.154151) = 0.983186
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    assert result == pytest.approx((300.0 / 350.0) ** 0.11, rel=RTOL)


def test_temperature_cooling_default_coefficient():
    # T_wall < T: (350/300)^0.25 = exp(0.25*0.154151) = 1.039290
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    assert result == pytest.approx((350.0 / 300.0) ** 0.25, rel=RTOL)


def test_viscosity_custom_heating_coefficient():
    # (4e-3/1e-3)^0.5 = 4^0.5 = 2
    result = wall_factor(mu=4e-3, mu_wall=1e-3, mu_heating_coeff=0.5,
                         mu_cooling_coeff=0.9, property_option='Viscosity')
    assert result == pytest.approx(2.0, rel=RTOL)


def test_viscosity_custom_cooling_coefficient():
    # (1e-3/4e-3)^0.5 = 0.25^0.5 = 0.5
    result = wall_factor(mu=1e-3, mu_wall=4e-3, mu_heating_coeff=0.9,
                         mu_cooling_coeff=0.5, property_option='Viscosity')
    assert result == pytest.approx(0.5, rel=RTOL)


def test_prandtl_custom_heating_coefficient():
    # (8/1)^(1/3) = 2
    result = wall_factor(Pr=8.0, Pr_wall=1.0, Pr_heating_coeff=1.0 / 3.0,
                         Pr_cooling_coeff=0.9, property_option='Prandtl')
    assert result == pytest.approx(2.0, rel=RTOL)


def test_prandtl_custom_cooling_coefficient():
    # (1/16)^0.25 = 0.5
    result = wall_factor(Pr=1.0, Pr_wall=16.0, Pr_heating_coeff=0.9,
                         Pr_cooling_coeff=0.25, property_option='Prandtl')
    assert result == pytest.approx(0.5, rel=RTOL)


def test_temperature_custom_heating_coefficient():
    # (300/600)^-0.5 = 2^0.5 = 1.414214
    result = wall_factor(T=300, T_wall=600, T_heating_coeff=-0.5,
                         T_cooling_coeff=0.9, property_option='Temperature')
    assert result == pytest.approx(np.sqrt(2.0), rel=RTOL)


def test_temperature_custom_cooling_coefficient():
    # (600/300)^0 = 1
    result = wall_factor(T=600, T_wall=300, T_heating_coeff=0.9,
                         T_cooling_coeff=0.0, property_option='Temperature')
    assert result == pytest.approx(1.0, rel=RTOL)


@pytest.mark.parametrize('kwargs', [
    {'mu': 1e-3, 'mu_wall': 1e-3, 'property_option': 'Viscosity'},
    {'Pr': 5.0, 'Pr_wall': 5.0, 'property_option': 'Prandtl'},
    {'T': 320, 'T_wall': 320, 'property_option': 'Temperature'},
])
def test_equal_properties_give_unity(kwargs):
    # ratio = 1, and 1^n = 1 for either coefficient
    assert wall_factor(**kwargs) == pytest.approx(1.0, rel=RTOL)


# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are presented as turbulent-liquid defaults, I would expect no liquid default for (T/T_wall)^n, because these give a factor below 1 for heating while the viscosity form gives above 1.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, I would expect float, because these are continuous quantities and liquid viscosities are far below 1 Pa*s.
# LOOKS WRONG: the documentation is described as citing its source paper, I would expect a reference for the equation and the 0.11/0.25 exponents, but the text supplied contains none.

# NOT SETTLED: heating versus cooling for gases with 'Viscosity' or 'Prandtl', should the direction assume liquid behaviour (viscosity falls as temperature rises) or follow T and T_wall when these are also given?
