import numpy as np
import pytest

from fluids.core import Bejan_L


def check(actual, expected):
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_documented_example():
    # 1e4 * 1^2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    check(Bejan_L(1E4, 1, 1E-3, 1E-6), 1e13)


def test_all_distinct_values():
    # 3 * 5^2 / (2 * 7) = 75 / 14
    check(Bejan_L(3.0, 5.0, 2.0, 7.0), 75.0 / 14.0)


def test_unit_inputs():
    # 1 * 1^2 / (1 * 1) = 1
    check(Bejan_L(1.0, 1.0, 1.0, 1.0), 1.0)


def test_integer_inputs_use_true_division():
    # 1 * 3^2 / (2 * 4) = 9 / 8 = 1.125
    check(Bejan_L(1, 3, 2, 4), 1.125)


def test_water_like_properties():
    # 500 * 0.2^2 / (8.9e-4 * 1.43e-7) = 20 / 1.2727e-10
    check(Bejan_L(500.0, 0.2, 8.9e-4, 1.43e-7), 20.0 / 1.2727e-10)


def test_air_like_properties():
    # 100 * 0.5^2 / (1.8e-5 * 2.2e-5) = 25 / 3.96e-10
    check(Bejan_L(100.0, 0.5, 1.8e-5, 2.2e-5), 25.0 / 3.96e-10)


def test_small_result_below_one():
    # 0.001 * 0.01^2 / (10 * 0.5) = 1e-7 / 5 = 2e-8
    check(Bejan_L(0.001, 0.01, 10.0, 0.5), 2e-8)


def test_linear_in_pressure_drop():
    # base: 2 * 3^2 / (5 * 11) = 18 / 55; tripled dP: 54 / 55
    check(Bejan_L(2.0, 3.0, 5.0, 11.0), 18.0 / 55.0)
    check(Bejan_L(6.0, 3.0, 5.0, 11.0), 54.0 / 55.0)


def test_quadratic_in_length():
    # 2 * 30^2 / (5 * 11) = 1800 / 55
    check(Bejan_L(2.0, 30.0, 5.0, 11.0), 1800.0 / 55.0)


def test_inverse_in_viscosity():
    # 2 * 3^2 / (50 * 11) = 18 / 550
    check(Bejan_L(2.0, 3.0, 50.0, 11.0), 18.0 / 550.0)


def test_inverse_in_diffusivity():
    # 2 * 3^2 / (5 * 110) = 18 / 550
    check(Bejan_L(2.0, 3.0, 5.0, 110.0), 18.0 / 550.0)


def test_keyword_arguments():
    # 7 * 2^2 / (3 * 13) = 28 / 39
    check(Bejan_L(alpha=13.0, mu=3.0, L=2.0, dP=7.0), 28.0 / 39.0)


def test_numpy_scalar_inputs():
    # 4 * 3^2 / (2 * 5) = 36 / 10 = 3.6
    check(Bejan_L(np.float64(4.0), np.float64(3.0), np.float64(2.0), np.float64(5.0)), 3.6)


# LOOKS WRONG: `mu : float, optional` in the Parameters section, I would expect `mu : float`, because the signature gives no default and the equation requires viscosity.
