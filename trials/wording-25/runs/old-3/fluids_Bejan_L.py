import numpy as np
import pytest

from fluids.core import Bejan_L


def test_documented_example():
    # 1e4 * 1**2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    assert Bejan_L(1e4, 1, 1e-3, 1e-6) == pytest.approx(1e13, rel=1e-12)


def test_simple_values():
    # 200 * 3**2 / (0.5 * 0.25) = 1800 / 0.125 = 14400
    assert Bejan_L(200.0, 3.0, 0.5, 0.25) == pytest.approx(14400.0, rel=1e-12)


def test_result_below_one():
    # 5 * 0.2**2 / (2 * 4) = 0.2 / 8 = 0.025
    assert Bejan_L(5.0, 0.2, 2.0, 4.0) == pytest.approx(0.025, rel=1e-12)


def test_water_like_properties():
    # 101325 * 0.05**2 = 253.3125; 8.9e-4 * 1.43e-7 = 1.2727e-10
    expected = 253.3125 / 1.2727e-10
    assert Bejan_L(101325.0, 0.05, 8.9e-4, 1.43e-7) == pytest.approx(expected, rel=1e-12)


def test_keyword_arguments():
    # 7 * 4**2 / (2 * 8) = 112 / 16 = 7
    result = Bejan_L(alpha=8.0, mu=2.0, L=4.0, dP=7.0)
    assert result == pytest.approx(7.0, rel=1e-12)


def test_integer_inputs_do_not_truncate():
    # 1 * 1**2 / (2 * 2) = 0.25
    assert Bejan_L(1, 1, 2, 2) == pytest.approx(0.25, rel=1e-12)


def test_linear_in_pressure_drop():
    # base: 10 * 2**2 / (4 * 5) = 2; tripling dP gives 6
    assert Bejan_L(10.0, 2.0, 4.0, 5.0) == pytest.approx(2.0, rel=1e-12)
    assert Bejan_L(30.0, 2.0, 4.0, 5.0) == pytest.approx(6.0, rel=1e-12)


def test_quadratic_in_length():
    # 10 * 6**2 / (4 * 5) = 360 / 20 = 18
    assert Bejan_L(10.0, 6.0, 4.0, 5.0) == pytest.approx(18.0, rel=1e-12)


def test_inverse_in_viscosity():
    # 10 * 2**2 / (8 * 5) = 40 / 40 = 1
    assert Bejan_L(10.0, 2.0, 8.0, 5.0) == pytest.approx(1.0, rel=1e-12)


def test_inverse_in_diffusivity():
    # 10 * 2**2 / (4 * 10) = 40 / 40 = 1
    assert Bejan_L(10.0, 2.0, 4.0, 10.0) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("dP", np.logspace(-2, 6, 4).tolist())
@pytest.mark.parametrize("L", [1e-3, 0.7, 25.0])
def test_matches_equation_over_range(dP, L):
    mu, alpha = 1.8e-5, 2.2e-5
    # dP * L**2 / (1.8e-5 * 2.2e-5) = dP * L**2 / 3.96e-10
    expected = dP * L * L / 3.96e-10
    assert Bejan_L(dP, L, mu, alpha) == pytest.approx(expected, rel=1e-12)

# LOOKS WRONG: `mu` is documented as "float, optional", I would expect it to be required, because the signature gives it no default and the equation cannot be evaluated without it.
