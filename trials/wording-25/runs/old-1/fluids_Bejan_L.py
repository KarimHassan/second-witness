import numpy as np
import pytest

from fluids.core import Bejan_L


def test_documented_example():
    # 1e4 * 1**2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    assert Bejan_L(1E4, 1, 1E-3, 1E-6) == pytest.approx(1e13, rel=1e-12)


def test_all_distinct_values():
    # 200 * 3**2 / (0.5 * 0.25) = 1800 / 0.125 = 14400
    assert Bejan_L(200.0, 3.0, 0.5, 0.25) == pytest.approx(14400.0, rel=1e-12)


def test_water_like_properties():
    # 5000 * 0.2**2 / (1e-3 * 1.4e-7) = 200 / 1.4e-10 = 1.4285714285714286e12
    assert Bejan_L(5000.0, 0.2, 1e-3, 1.4e-7) == pytest.approx(1.4285714285714286e12, rel=1e-12)


def test_air_like_properties():
    # 100 * 0.05**2 / (1.8e-5 * 2.2e-5) = 0.25 / 3.96e-10 = 6.313131313131313e8
    assert Bejan_L(100.0, 0.05, 1.8e-5, 2.2e-5) == pytest.approx(6.313131313131313e8, rel=1e-12)


def test_integer_inputs():
    # 7 * 3**2 / (2 * 5) = 63 / 10 = 6.3
    assert Bejan_L(7, 3, 2, 5) == pytest.approx(6.3, rel=1e-12)


def test_keyword_arguments():
    # 12 * 5**2 / (4 * 3) = 300 / 12 = 25
    assert Bejan_L(dP=12.0, L=5.0, mu=4.0, alpha=3.0) == pytest.approx(25.0, rel=1e-12)


def test_linear_in_pressure_drop():
    # base: 10 * 2**2 / (4 * 5) = 2; tripled dP: 30 * 4 / 20 = 6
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


def test_numpy_scalar_inputs():
    # 8 * 0.5**2 / (0.1 * 0.2) = 2 / 0.02 = 100
    result = Bejan_L(np.float64(8.0), np.float64(0.5), np.float64(0.1), np.float64(0.2))
    assert result == pytest.approx(100.0, rel=1e-12)

# LOOKS WRONG: `mu` is documented as "float, optional", I would expect it to be a required float, because the signature gives it no default and the equation cannot be evaluated without it.
