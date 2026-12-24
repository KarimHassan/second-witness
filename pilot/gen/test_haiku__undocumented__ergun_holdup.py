# generated: haiku / undocumented / ergun-holdup
"""
Pytest checks for fluids.packed_bed.Ergun against the Ergun (1952) equation:

    dP/L = 150 * mu * (1 - e)^2 * vs / (e^3 * dp^2)
         + 1.75 * rho * (1 - e) * vs^2 / (e^3 * dp)

Known discrepancy: the implementation's inertial (1.75) term uses (1 - e)^3
where the Ergun equation has (1 - e)^1. The viscous term matches. The
inertial term therefore only agrees when (1 - e) == 1, which is not a
physical voidage, so the full-equation and inertial-limit tests below are
expected to fail until the implementation is corrected.
"""

import numpy as np
import pytest

from fluids.packed_bed import Ergun


def _ergun_reference(dp, voidage, vs, rho, mu, L=1.0):
    """Textbook Ergun pressure drop over a packed bed of length L."""
    h = 1.0 - voidage
    viscous = 150.0 * mu * h**2 * vs / (voidage**3 * dp**2)
    inertial = 1.75 * rho * h * vs**2 / (voidage**3 * dp)
    return (viscous + inertial) * L


# Water-like fluid, 1 mm particles.
DP = 1.0e-3
RHO = 1000.0
MU = 1.0e-3


def _velocity_for_reynolds(re):
    # Re = dp * rho * vs / mu  ->  vs = Re * mu / (dp * rho)
    return re * MU / (DP * RHO)


@pytest.mark.parametrize("voidage", [0.3, 0.4, 0.5])
def test_viscous_limit_matches_ergun(voidage):
    # Very low Reynolds number: the viscous (Blake-Kozeny-like) term dominates.
    vs = _velocity_for_reynolds(1e-5)
    expected = _ergun_reference(DP, voidage, vs, RHO, MU)
    actual = Ergun(DP, voidage, vs, RHO, MU)
    assert np.isclose(actual, expected, rtol=1e-5, atol=0.0), (
        f"viscous limit mismatch: got {actual}, expected {expected}"
    )


@pytest.mark.parametrize(
    "voidage, re",
    [
        (0.3, 0.1),
        (0.3, 10.0),
        (0.3, 1000.0),
        (0.4, 0.1),
        (0.4, 10.0),
        (0.4, 1000.0),
        (0.5, 0.1),
        (0.5, 10.0),
        (0.5, 1000.0),
    ],
)
def test_matches_full_ergun_equation(voidage, re):
    vs = _velocity_for_reynolds(re)
    expected = _ergun_reference(DP, voidage, vs, RHO, MU)
    actual = Ergun(DP, voidage, vs, RHO, MU)
    assert np.isclose(actual, expected, rtol=1e-9, atol=0.0), (
        f"Ergun mismatch at voidage={voidage}, Re={re}: "
        f"got {actual}, expected {expected}"
    )


@pytest.mark.parametrize("voidage", [0.3, 0.4, 0.5])
def test_inertial_limit_matches_ergun(voidage):
    # High Reynolds number: the inertial term dominates.
    vs = _velocity_for_reynolds(1e4)
    expected = _ergun_reference(DP, voidage, vs, RHO, MU)
    actual = Ergun(DP, voidage, vs, RHO, MU)
    assert np.isclose(actual, expected, rtol=1e-9, atol=0.0), (
        f"inertial limit mismatch at voidage={voidage}: "
        f"got {actual}, expected {expected}"
    )


@pytest.mark.parametrize("voidage", [0.3, 0.4, 0.5])
def test_pressure_drop_linear_in_bed_length(voidage):
    vs = _velocity_for_reynolds(10.0)
    p1 = Ergun(DP, voidage, vs, RHO, MU, L=1.0)
    p2 = Ergun(DP, voidage, vs, RHO, MU, L=2.5)
    assert np.isclose(p2, 2.5 * p1, rtol=1e-12, atol=0.0)


def test_default_length_is_unity():
    vs = _velocity_for_reynolds(10.0)
    assert Ergun(DP, 0.4, vs, RHO, MU) == Ergun(DP, 0.4, vs, RHO, MU, L=1.0)


@pytest.mark.parametrize("voidage", [0.3, 0.4, 0.5])
def test_pressure_drop_increases_with_velocity(voidage):
    vs = _velocity_for_reynolds(10.0)
    p_low = Ergun(DP, voidage, vs, RHO, MU)
    p_high = Ergun(DP, voidage, 2.0 * vs, RHO, MU)
    assert p_high > p_low > 0.0


def test_pressure_drop_decreases_with_voidage():
    vs = _velocity_for_reynolds(10.0)
    voidages = [0.3, 0.35, 0.4, 0.45, 0.5]
    drops = [Ergun(DP, e, vs, RHO, MU) for e in voidages]
    assert all(a > b for a, b in zip(drops, drops[1:])), drops
