# generated: astra / code-visible / ergun-holdup
import numpy as np
import pytest

from fluids.packed_bed import Ergun


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L",
    [
        (8e-4, 0.40, 1e-3, 1000.0, 1e-3, 1.0),
        (1e-2, 0.50, 1e-2, 1000.0, 1e-3, 1.0),
        (2e-3, 0.35, 5e-3, 998.0, 1.2e-3, 0.5),
        (5e-3, 0.45, 0.1, 850.0, 2e-3, 2.5),
        (1e-2, 0.60, 1.0, 1.2, 1.8e-5, 3.0),
        (3e-3, 0.30, 0.4, 1000.0, 1e-3, 0.25),
        (4e-3, 0.70, 0.02, 900.0, 5e-3, 4.0),
    ],
)
def test_ergun_matches_pressure_drop_equation(dp, voidage, vs, rho, mu, L):
    viscous = 150.0 * mu * (1.0 - voidage)**2 * vs * L / (voidage**3 * dp**2)
    inertial = 1.75 * (1.0 - voidage) * rho * vs**2 * L / (voidage**3 * dp)
    expected = viscous + inertial

    actual = Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)

    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_ergun_documented_example():
    actual = Ergun(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert actual == pytest.approx(1338.8671875, rel=1e-12)


def test_ergun_hand_calculated_pressure_drop():
    # The viscous and inertial contributions are 30 Pa and 70 Pa.
    actual = Ergun(dp=0.01, voidage=0.5, vs=0.01, rho=1000.0, mu=0.001)
    assert actual == pytest.approx(100.0, rel=1e-12)


@pytest.mark.parametrize("voidage", [0.25, 0.35, 0.4, 0.5, 0.65, 0.8])
def test_ergun_inertial_contribution(voidage):
    dp = 0.005
    vs = 0.05
    mu = 0.001
    L = 1.5
    rho_low = 500.0
    rho_high = 1000.0

    # Subtracting pressures at two densities eliminates the viscous term.
    low = Ergun(dp, voidage, vs, rho_low, mu, L)
    high = Ergun(dp, voidage, vs, rho_high, mu, L)
    expected_difference = (
        1.75 * (1.0 - voidage) * (rho_high - rho_low) * vs**2 * L
        / (voidage**3 * dp)
    )

    assert high - low == pytest.approx(expected_difference, rel=1e-12)


@pytest.mark.parametrize("voidage", [0.25, 0.4, 0.5, 0.65, 0.8])
def test_ergun_viscous_contribution(voidage):
    dp = 0.002
    vs = 0.01
    rho = 1000.0
    L = 0.75
    mu_low = 0.001
    mu_high = 0.004

    # Subtracting pressures at two viscosities eliminates the inertial term.
    low = Ergun(dp, voidage, vs, rho, mu_low, L)
    high = Ergun(dp, voidage, vs, rho, mu_high, L)
    expected_difference = (
        150.0 * (mu_high - mu_low) * (1.0 - voidage)**2 * vs * L
        / (voidage**3 * dp**2)
    )

    assert high - low == pytest.approx(expected_difference, rel=1e-12)


@pytest.mark.parametrize("modified_reynolds", [1.01, 10.0, 100.0, 700.0, 2299.0])
@pytest.mark.parametrize("voidage", [0.3, 0.45, 0.6])
def test_ergun_dimensionless_friction_factor(modified_reynolds, voidage):
    dp = 0.003
    rho = 1000.0
    mu = 0.001
    L = 2.0
    vs = modified_reynolds * mu * (1.0 - voidage) / (rho * dp)

    pressure_drop = Ergun(dp, voidage, vs, rho, mu, L)
    friction_factor = (
        pressure_drop * dp * voidage**3
        / (rho * vs**2 * L * (1.0 - voidage))
    )
    expected = 150.0 / modified_reynolds + 1.75

    assert friction_factor == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("L", [0.0, 0.01, 0.5, 1.0, 2.0, 10.0])
def test_ergun_length_scaling(L):
    params = dict(dp=0.004, voidage=0.42, vs=0.03, rho=998.0, mu=0.001)
    unit_pressure_drop = Ergun(**params, L=1.0)
    actual = Ergun(**params, L=L)

    assert actual == pytest.approx(unit_pressure_drop * L, rel=1e-12, abs=0.0)


def test_ergun_default_length_is_one_meter():
    params = dict(dp=0.003, voidage=0.38, vs=0.025, rho=950.0, mu=0.002)
    assert Ergun(**params) == Ergun(**params, L=1.0)


def test_ergun_velocity_dependence():
    # For these parameters, the equation reduces to 3000*v + 700000*v**2.
    velocities = np.array([0.001, 0.005, 0.01, 0.025, 0.05, 0.1])
    expected = 3000.0 * velocities + 700000.0 * velocities**2
    actual = np.array([
        Ergun(dp=0.01, voidage=0.5, vs=float(v), rho=1000.0, mu=0.001)
        for v in velocities
    ])

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
