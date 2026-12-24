# generated: astra / undocumented / ergun-holdup
import numpy as np
import pytest

from fluids.packed_bed import Ergun


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L, expected",
    [
        (0.01, 0.5, 0.1, 1000.0, 0.001, 1.0, 7300.0),
        (0.002, 0.4, 0.01, 1000.0, 0.001, 1.0, 2929.6875),
        (0.01, 0.5, 0.1, 1000.0, 0.001, 2.5, 18250.0),
    ],
)
def test_ergun_known_pressure_drops(dp, voidage, vs, rho, mu, L, expected):
    actual = Ergun(dp, voidage, vs, rho, mu, L)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L",
    [
        (0.0001, 0.35, 0.00001, 998.0, 0.001, 0.5),
        (0.0008, 0.4, 0.001, 1000.0, 0.001, 1.0),
        (0.003, 0.45, 0.05, 850.0, 0.005, 2.0),
        (0.01, 0.6, 1.0, 1.225, 1.81e-5, 3.5),
        (0.025, 0.38, 2.0, 1000.0, 0.00089, 0.75),
        (0.005, 0.2, 0.02, 1200.0, 0.1, 5.0),
        (0.001, 0.95, 0.5, 1.2, 1.8e-5, 0.1),
    ],
)
def test_ergun_against_standard_equation(dp, voidage, vs, rho, mu, L):
    viscous = 150.0 * mu * vs * (1.0 - voidage)**2 / (dp**2 * voidage**3)
    inertial = 1.75 * rho * vs**2 * (1.0 - voidage) / (dp * voidage**3)
    expected = L * (viscous + inertial)

    actual = Ergun(dp, voidage, vs, rho, mu, L)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_ergun_default_length():
    actual = Ergun(0.01, 0.5, 0.1, 1000.0, 0.001)
    np.testing.assert_allclose(actual, 7300.0, rtol=1e-12, atol=0.0)


def test_ergun_zero_length():
    assert Ergun(0.005, 0.4, 0.1, 1000.0, 0.001, L=0.0) == 0.0


def test_ergun_unit_voidage():
    assert Ergun(0.005, 1.0, 0.1, 1000.0, 0.001) == 0.0


@pytest.mark.parametrize("factor", [0.1, 0.5, 2.0, 10.0])
def test_ergun_linear_length_scaling(factor):
    args = (0.003, 0.42, 0.08, 998.0, 0.001)
    baseline = Ergun(*args, L=1.0)
    actual = Ergun(*args, L=factor)
    np.testing.assert_allclose(actual, factor * baseline, rtol=1e-12, atol=0.0)


def test_ergun_viscous_contribution():
    dp, voidage, vs, rho, mu = 0.004, 0.4, 0.03, 1000.0, 0.002
    baseline = Ergun(dp, voidage, vs, rho, mu)
    doubled_viscosity = Ergun(dp, voidage, vs, rho, 2.0 * mu)

    expected_difference = (
        150.0 * mu * vs * (1.0 - voidage)**2 / (dp**2 * voidage**3)
    )
    np.testing.assert_allclose(
        doubled_viscosity - baseline, expected_difference, rtol=1e-12, atol=0.0
    )


def test_ergun_inertial_contribution():
    dp, voidage, vs, rho, mu = 0.004, 0.4, 0.03, 1000.0, 0.002
    baseline = Ergun(dp, voidage, vs, rho, mu)
    doubled_density = Ergun(dp, voidage, vs, 2.0 * rho, mu)

    expected_difference = (
        1.75 * rho * vs**2 * (1.0 - voidage) / (dp * voidage**3)
    )
    np.testing.assert_allclose(
        doubled_density - baseline, expected_difference, rtol=1e-12, atol=0.0
    )
