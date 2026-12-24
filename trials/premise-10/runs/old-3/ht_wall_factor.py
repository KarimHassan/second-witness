import numpy as np
import pytest

from ht.core import wall_factor

REL = 1e-12


def test_documented_example():
    # Pr > Pr_wall (liquid being heated): (1.2/1.1)^0.11 = exp(0.11*0.0870114) = 1.0096172
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1, T=300,
                         T_wall=350, property_option='Prandtl')
    assert result == pytest.approx(1.0096172023817749, rel=REL)


def test_default_option_is_prandtl():
    # (1.2/1.1)^0.11 = 1.0096172; the viscosity inputs would give a different value
    result = wall_factor(mu=8e-4, mu_wall=3e-4, Pr=1.2, Pr_wall=1.1)
    assert result == pytest.approx((1.2 / 1.1) ** 0.11, rel=REL)


def test_prandtl_heating():
    # (5.0/3.0)^0.11 = exp(0.11*0.5108256) = 1.057798
    result = wall_factor(Pr=5.0, Pr_wall=3.0, property_option='Prandtl')
    assert result == pytest.approx((5.0 / 3.0) ** 0.11, rel=REL)


def test_prandtl_cooling():
    # (1.1/1.2)^0.25 = exp(0.25*-0.0870114) = 0.978482
    result = wall_factor(Pr=1.1, Pr_wall=1.2, property_option='Prandtl')
    assert result == pytest.approx((1.1 / 1.2) ** 0.25, rel=REL)


def test_viscosity_heating():
    # liquid heated, mu_wall < mu: (8e-4/3e-4)^0.11 = exp(0.11*0.980829) = 1.113926
    result = wall_factor(mu=8e-4, mu_wall=3e-4, property_option='Viscosity')
    assert result == pytest.approx((8e-4 / 3e-4) ** 0.11, rel=REL)


def test_viscosity_cooling():
    # liquid cooled, mu_wall > mu: (3e-4/8e-4)^0.25 = exp(0.25*-0.980829) = 0.782542
    result = wall_factor(mu=3e-4, mu_wall=8e-4, property_option='Viscosity')
    assert result == pytest.approx((3e-4 / 8e-4) ** 0.25, rel=REL)


def test_temperature_heating():
    # T_wall > T: (300/350)^0.11 = exp(0.11*-0.1541507) = 0.983186
    result = wall_factor(T=300, T_wall=350, property_option='Temperature')
    assert result == pytest.approx((300.0 / 350.0) ** 0.11, rel=REL)


def test_temperature_cooling():
    # T_wall < T: (350/300)^0.25 = exp(0.25*0.1541507) = 1.039290
    result = wall_factor(T=350, T_wall=300, property_option='Temperature')
    assert result == pytest.approx((350.0 / 300.0) ** 0.25, rel=REL)


def test_custom_prandtl_coefficients():
    # heating: (4/2)^0.3 = 2^0.3 = 1.231144
    # cooling: (2/4)^0.4 = 0.5^0.4 = 0.757858
    kwargs = dict(Pr_heating_coeff=0.3, Pr_cooling_coeff=0.4,
                  property_option='Prandtl')
    assert wall_factor(Pr=4.0, Pr_wall=2.0, **kwargs) == pytest.approx(2.0 ** 0.3, rel=REL)
    assert wall_factor(Pr=2.0, Pr_wall=4.0, **kwargs) == pytest.approx(0.5 ** 0.4, rel=REL)


def test_custom_viscosity_coefficients():
    # heating: (2e-3/1e-3)^0.14 = 2^0.14 = 1.101905
    # cooling: (1e-3/2e-3)^0.2 = 0.5^0.2 = 0.870551
    kwargs = dict(mu_heating_coeff=0.14, mu_cooling_coeff=0.2,
                  property_option='Viscosity')
    assert wall_factor(mu=2e-3, mu_wall=1e-3, **kwargs) == pytest.approx(2.0 ** 0.14, rel=REL)
    assert wall_factor(mu=1e-3, mu_wall=2e-3, **kwargs) == pytest.approx(0.5 ** 0.2, rel=REL)


def test_custom_temperature_coefficients():
    # heating: (300/600)^0.5 = 0.5^0.5 = 0.707107
    # cooling: (600/300)^0.36 = 2^0.36 = 1.283426
    kwargs = dict(T_heating_coeff=0.5, T_cooling_coeff=0.36,
                  property_option='Temperature')
    assert wall_factor(T=300, T_wall=600, **kwargs) == pytest.approx(0.5 ** 0.5, rel=REL)
    assert wall_factor(T=600, T_wall=300, **kwargs) == pytest.approx(2.0 ** 0.36, rel=REL)


@pytest.mark.parametrize("ratio", [0.1, 0.5, 0.9, 1.1, 2.0, 10.0])
def test_prandtl_range_of_ratios(ratio):
    # ratio^0.11 if ratio > 1 (heating), ratio^0.25 if ratio < 1 (cooling)
    n = 0.11 if ratio > 1 else 0.25
    result = wall_factor(Pr=3.0 * ratio, Pr_wall=3.0, property_option='Prandtl')
    assert np.isclose(result, np.power(ratio, n), rtol=1e-12, atol=0.0)

# LOOKS WRONG: T_heating_coeff=0.11 and T_cooling_coeff=0.25 are stated as defaults for a temperature ratio; I would expect about 0.5 and 0 for (T/T_wall)^n in turbulent gases (Kays), because 0.11 and 0.25 are liquid viscosity-ratio exponents.
# LOOKS WRONG: mu, mu_wall, T and T_wall are annotated as int, but should be float, because viscosities such as 8e-4 Pa*s and temperatures in K are real-valued.
# NOT SETTLED: heating versus cooling from mu or Pr alone depends on the fluid, since gas viscosity rises with temperature unlike liquid viscosity; should these options assume a liquid, or how should a gas be handled?
