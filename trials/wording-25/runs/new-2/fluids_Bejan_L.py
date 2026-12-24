import numpy as np
import pytest

from fluids.core import Bejan_L


def test_documented_example():
    # 1e4 * 1**2 / (1e-3 * 1e-6) = 1e4 / 1e-9 = 1e13
    assert Bejan_L(1E4, 1, 1E-3, 1E-6) == pytest.approx(1e13, rel=1e-12)


def test_unit_inputs():
    # 1 * 1**2 / (1 * 1) = 1
    assert Bejan_L(1.0, 1.0, 1.0, 1.0) == pytest.approx(1.0, rel=1e-12)


def test_distinct_small_integers():
    # 3 * 7**2 / (2 * 5) = 147 / 10 = 14.7
    assert Bejan_L(3.0, 7.0, 2.0, 5.0) == pytest.approx(14.7, rel=1e-12)


def test_liquid_like_values():
    # 2500 * 0.5**2 / (2e-3 * 1.5e-7) = 625 / 3e-10 = 2.0833333333333333e12
    assert Bejan_L(2500.0, 0.5, 2e-3, 1.5e-7) == pytest.approx(2.0833333333333333e12, rel=1e-12)


def test_water_like_values():
    # 101325 * 2**2 / (8.9e-4 * 1.43e-7) = 405300 / 1.2727e-10 = 3.1845682407e15
    assert Bejan_L(101325.0, 2.0, 8.9e-4, 1.43e-7) == pytest.approx(3.1845682407e15, rel=1e-9)


def test_air_like_values():
    # 10 * 0.01**2 / (1.8e-5 * 2.2e-5) = 1e-3 / 3.96e-10 = 2525252.5252525253
    assert Bejan_L(10.0, 0.01, 1.8e-5, 2.2e-5) == pytest.approx(2525252.5252525253, rel=1e-12)


def test_length_below_one():
    # 1e4 * (1e-3)**2 / (1e-3 * 1e-6) = 1e-2 / 1e-9 = 1e7
    assert Bejan_L(1e4, 1e-3, 1e-3, 1e-6) == pytest.approx(1e7, rel=1e-12)


def test_keyword_arguments():
    # 3 * 7**2 / (2 * 5) = 14.7
    assert Bejan_L(alpha=5.0, mu=2.0, L=7.0, dP=3.0) == pytest.approx(14.7, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_linear_in_pressure_drop(factor):
    # base = 14.7; Be is proportional to dP, so expected = 14.7 * factor
    assert Bejan_L(3.0 * factor, 7.0, 2.0, 5.0) == pytest.approx(14.7 * factor, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_quadratic_in_length(factor):
    # base = 14.7; Be is proportional to L**2, so expected = 14.7 * factor**2
    assert Bejan_L(3.0, 7.0 * factor, 2.0, 5.0) == pytest.approx(14.7 * factor**2, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_inverse_in_viscosity(factor):
    # base = 14.7; Be is proportional to 1/mu, so expected = 14.7 / factor
    assert Bejan_L(3.0, 7.0, 2.0 * factor, 5.0) == pytest.approx(14.7 / factor, rel=1e-12)


@pytest.mark.parametrize("factor", [0.1, 2.0, 10.0])
def test_inverse_in_thermal_diffusivity(factor):
    # base = 14.7; Be is proportional to 1/alpha, so expected = 14.7 / factor
    assert Bejan_L(3.0, 7.0, 2.0, 5.0 * factor) == pytest.approx(14.7 / factor, rel=1e-12)


def test_invariant_under_change_of_units():
    # Length in mm, mass in kg, time in s: dP -> dP/1000, L -> L*1000,
    # mu -> mu/1000, alpha -> alpha*1e6; a dimensionless result stays
    # 2500 * 0.5**2 / (2e-3 * 1.5e-7) = 2.0833333333333333e12
    result = Bejan_L(2500.0 / 1000, 0.5 * 1000, 2e-3 / 1000, 1.5e-7 * 1e6)
    assert result == pytest.approx(2.0833333333333333e12, rel=1e-12)


def test_returns_finite_scalar():
    # 3 * 7**2 / (2 * 5) = 14.7
    result = Bejan_L(3.0, 7.0, 2.0, 5.0)
    assert np.ndim(result) == 0
    assert np.isfinite(result)

# LOOKS WRONG: `mu` is documented as "float, optional", but the signature gives it no default; I would expect plain "float", since the equation cannot be evaluated without viscosity.

# WORDING: "Termed a dimensionless number by someone in 1988" is vague and garbled; it should name who introduced the term "Bejan number" in 1988 and cite that work.
