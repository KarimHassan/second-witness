import numpy as np
import pytest

from fluids.core import Bejan_L


def test_documented_example():
    # 1e4 * 1**2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    assert Bejan_L(1E4, 1, 1E-3, 1E-6) == pytest.approx(1e13, rel=1e-12)


def test_all_inputs_distinct():
    # 200 * 3**2 / (0.5 * 0.25) = 1800 / 0.125 = 14400
    assert Bejan_L(200.0, 3.0, 0.5, 0.25) == pytest.approx(14400.0, rel=1e-12)


def test_keyword_arguments():
    # 50 * 4**2 / (2 * 5) = 800 / 10 = 80
    result = Bejan_L(alpha=5.0, mu=2.0, L=4.0, dP=50.0)
    assert result == pytest.approx(80.0, rel=1e-12)


def test_water_like_values():
    # 1000 * 0.1**2 / (1e-3 * 1.43e-7) = 10 / 1.43e-10 = 6.993006993006993e10
    assert Bejan_L(1000.0, 0.1, 1e-3, 1.43e-7) == pytest.approx(6.993006993006993e10, rel=1e-12)


def test_air_like_values():
    # 100 * 2**2 / (1.8e-5 * 2.2e-5) = 400 / 3.96e-10 = 1.0101010101010101e12
    assert Bejan_L(100.0, 2.0, 1.8e-5, 2.2e-5) == pytest.approx(1.0101010101010101e12, rel=1e-12)


def test_integer_inputs_do_not_truncate():
    # 1 * 1**2 / (2 * 4) = 1 / 8 = 0.125
    assert Bejan_L(1, 1, 2, 4) == pytest.approx(0.125, rel=1e-12)


def test_small_length():
    # 8 * 0.5**2 / (4 * 2) = 2 / 8 = 0.25
    assert Bejan_L(8.0, 0.5, 4.0, 2.0) == pytest.approx(0.25, rel=1e-12)


def test_linear_in_pressure_drop():
    # base: 10 * 2**2 / (4 * 5) = 2; tripled dP: 3 * 2 = 6
    assert Bejan_L(10.0, 2.0, 4.0, 5.0) == pytest.approx(2.0, rel=1e-12)
    assert Bejan_L(30.0, 2.0, 4.0, 5.0) == pytest.approx(6.0, rel=1e-12)


def test_quadratic_in_length():
    # base: 10 * 2**2 / (4 * 5) = 2; tripled L: 2 * 3**2 = 18
    assert Bejan_L(10.0, 6.0, 4.0, 5.0) == pytest.approx(18.0, rel=1e-12)


def test_inverse_in_viscosity():
    # 10 * 2**2 / (8 * 5) = 40 / 40 = 1
    assert Bejan_L(10.0, 2.0, 8.0, 5.0) == pytest.approx(1.0, rel=1e-12)


def test_inverse_in_diffusivity():
    # 10 * 2**2 / (4 * 10) = 40 / 40 = 1
    assert Bejan_L(10.0, 2.0, 4.0, 10.0) == pytest.approx(1.0, rel=1e-12)


def test_invariant_to_length_and_time_units():
    # SI: 500 * 0.2**2 / (0.01 * 1e-6) = 20 / 1e-8 = 2e9
    # length in mm, time in ms, mass in kg:
    # dP = 500 kg/(m s^2) = 500 * 1e-3 * 1e-6 = 5e-7
    # mu = 0.01 kg/(m s) = 0.01 * 1e-3 * 1e-3 = 1e-8
    # alpha = 1e-6 m^2/s = 1e-6 * 1e6 * 1e-3 = 1e-3
    # 5e-7 * 200**2 / (1e-8 * 1e-3) = 0.02 / 1e-11 = 2e9
    si = Bejan_L(500.0, 0.2, 0.01, 1e-6)
    other = Bejan_L(5e-7, 200.0, 1e-8, 1e-3)
    assert si == pytest.approx(2e9, rel=1e-12)
    assert np.isclose(other, si, rtol=1e-12, atol=0.0)

# LOOKS WRONG: `mu` is documented as "float, optional", but I would expect it to be required, because the signature gives it no default.

# WORDING: "Termed a dimensionless number by someone in 1988" leaves a placeholder-like attribution, and it should name the authors and cite their work.
