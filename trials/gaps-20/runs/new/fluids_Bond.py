import numpy as np
import pytest

from fluids.core import Bond

# Standard gravity, m/s^2. The documented example below is consistent with this value.
G = 9.80665


def test_documented_example():
    # (1000 - 1.2) * 2^2 = 3995.2; 3995.2 / 0.0589 = 67830.2207...
    # 67830.2207... * 9.80665 = 665187.23...
    assert Bond(1000.0, 1.2, 0.0589, 2.0) == pytest.approx(665187.2339558573, rel=1e-12)


def test_unit_inputs_give_standard_gravity():
    # 9.80665 * (2 - 1) * 1^2 / 1 = 9.80665
    assert Bond(2.0, 1.0, 1.0, 1.0) == pytest.approx(9.80665, rel=1e-12)


def test_zero_gas_density():
    # 9.80665 * (1000 - 0) * 1^2 / 1 = 9806.65
    assert Bond(1000.0, 0.0, 1.0, 1.0) == pytest.approx(9806.65, rel=1e-12)


def test_dense_gas():
    # (800 - 300) * 0.01^2 = 0.05; 0.05 / 0.02 = 2.5; 2.5 * 9.80665 = 24.516625
    assert Bond(800.0, 300.0, 0.02, 0.01) == pytest.approx(24.516625, rel=1e-12)


def test_millimetre_length_scale():
    # (998 - 1.2) * 0.001^2 = 0.0009968
    # 9.80665 * 0.0009968 = 0.00977526872; / 0.072 = 0.135767621111...
    assert Bond(998.0, 1.2, 0.072, 0.001) == pytest.approx(0.00977526872 / 0.072, rel=1e-12)


@pytest.mark.parametrize(
    "rhol, rhog, sigma, L",
    [
        (1000.0, 1.2, 0.072, 0.005),
        (13546.0, 1.2, 0.485, 0.01),
        (450.0, 40.0, 0.005, 0.25),
        (789.0, 1.6, 0.022, 1e-6),
    ],
)
def test_matches_documented_equation(rhol, rhog, sigma, L):
    # expected = g * (rhol - rhog) * L^2 / sigma, evaluated for each parameter row
    expected = G * (rhol - rhog) * L**2 / sigma
    assert np.isclose(Bond(rhol, rhog, sigma, L), expected, rtol=1e-12, atol=0.0)


def test_quadratic_in_length():
    # tripling L multiplies Bo by 3^2 = 9
    assert Bond(1000.0, 1.2, 0.072, 0.03) == pytest.approx(
        9.0 * Bond(1000.0, 1.2, 0.072, 0.01), rel=1e-12
    )


def test_inverse_in_surface_tension():
    # doubling sigma multiplies Bo by 1/2
    assert Bond(1000.0, 1.2, 0.144, 0.01) == pytest.approx(
        0.5 * Bond(1000.0, 1.2, 0.072, 0.01), rel=1e-12
    )


def test_depends_on_density_difference():
    # 1000 - 100 = 900 and 950 - 50 = 900, so both give the same Bo
    assert Bond(1000.0, 100.0, 0.05, 0.02) == pytest.approx(
        Bond(950.0, 50.0, 0.05, 0.02), rel=1e-12
    )
