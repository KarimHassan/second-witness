import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


# VRF(estimate) = VAR(estimate) / sigma^2. For a linear, time-invariant filter
# driven by white noise of variance sigma^2, VAR(out_n) = sigma^2 * sum(h_i^2),
# where h_i is the response of that output to a unit impulse. So each VRF is
# the sum of squares of the impulse response of x, dx and ddx.
def _impulse_vrf(dt, g, h, k, steps):
    f = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k)
    totals = np.zeros(3)
    for n in range(steps):
        f.update(1.0 if n == 0 else 0.0)
        response = np.array([f.x, f.dx, f.ddx], dtype=float)
        totals += response ** 2
    # The response must have died out, or the truncated sum is meaningless.
    assert np.all(np.abs(response) < 1e-10)
    return totals


def _critically_damped(theta):
    g = 1.0 - theta ** 3
    h = 1.5 * (1.0 - theta ** 2) * (1.0 - theta)
    k = 0.5 * (1.0 - theta) ** 3
    return g, h, k


def test_returns_three_values():
    f = GHKFilter(0.0, 0.0, 0.0, 1.0, 0.5, 0.2, 0.02)
    assert len(f.VRF()) == 3


# Deadbeat gains g=1, h=1.5, k=0.5 with Brookner's recursion (ddx gain 2k/dt^2)
# give the exact quadratic through the last three measurements:
#   x   = z_n
#   dx  = (3 z_n - 4 z_(n-1) + z_(n-2)) / (2 dt)
#   ddx = (z_n - 2 z_(n-1) + z_(n-2)) / dt^2
@pytest.mark.parametrize("dt, expected", [
    # x: 1; dx: (9 + 16 + 1) / (4 * 1) = 6.5; ddx: (1 + 4 + 1) / 1 = 6
    (1.0, (1.0, 6.5, 6.0)),
    # x: 1; dx: 26 / (4 * 4) = 1.625; ddx: 6 / 16 = 0.375
    (2.0, (1.0, 1.625, 0.375)),
    # x: 1; dx: 26 / (4 * 0.25) = 26; ddx: 6 / 0.0625 = 96
    (0.5, (1.0, 26.0, 96.0)),
])
def test_deadbeat_gains_match_three_point_quadratic(dt, expected):
    g, h, k = 1.0, 1.5, 0.5
    result = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k).VRF()
    assert result[0] == pytest.approx(expected[0])
    assert result[1] == pytest.approx(expected[1])
    assert result[2] == pytest.approx(expected[2])


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("dt", [0.1, 1.0, 3.0])
def test_x_vrf_matches_definition_critically_damped(theta, dt):
    g, h, k = _critically_damped(theta)
    expected = _impulse_vrf(dt, g, h, k, 600)[0]  # sum of x impulse^2
    result = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k).VRF()
    assert result[0] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("dt", [0.1, 1.0, 3.0])
def test_dx_vrf_matches_definition_critically_damped(theta, dt):
    g, h, k = _critically_damped(theta)
    expected = _impulse_vrf(dt, g, h, k, 600)[1]  # sum of dx impulse^2
    result = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k).VRF()
    assert result[1] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("theta", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("dt", [0.1, 1.0, 3.0])
def test_ddx_vrf_matches_definition_critically_damped(theta, dt):
    g, h, k = _critically_damped(theta)
    expected = _impulse_vrf(dt, g, h, k, 600)[2]  # sum of ddx impulse^2
    result = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k).VRF()
    assert result[2] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("g, h, k", [
    (0.5, 0.2, 0.02),
    (0.8, 0.5, 0.1),
])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_vrf_matches_definition_general_gains(g, h, k, index):
    dt = 0.7
    expected = _impulse_vrf(dt, g, h, k, 3000)[index]  # sum of impulse^2
    result = GHKFilter(0.0, 0.0, 0.0, dt, g, h, k).VRF()
    assert result[index] == pytest.approx(expected, rel=1e-7)


def test_vrf_does_not_depend_on_initial_state():
    # A variance ratio of a linear filter depends on gains and dt only.
    f = GHKFilter(10.0, -3.0, 2.0, 1.0, 1.0, 1.5, 0.5)
    result = f.VRF()
    assert result[0] == pytest.approx(1.0)  # 1
    assert result[1] == pytest.approx(6.5)  # (9 + 16 + 1) / 4
    assert result[2] == pytest.approx(6.0)  # 1 + 4 + 1


def test_vrf_with_array_state():
    f = GHKFilter(np.array([1.0, 2.0]), np.array([0.0, 0.0]),
                  np.array([0.0, 0.0]), 1.0, 1.0, 1.5, 0.5)
    result = f.VRF()
    np.testing.assert_allclose(result[0], 1.0)  # 1
    np.testing.assert_allclose(result[1], 6.5)  # (9 + 16 + 1) / 4
    np.testing.assert_allclose(result[2], 6.0)  # 1 + 4 + 1


# LOOKS WRONG: the class doc says x[1] and x[2] hold the derivatives and mentions an "order", but the constructor takes separate dx and ddx and no order; this text seems copied from another filter.
# LOOKS WRONG: VRF returns are typed "type(x)", but a variance ratio depends only on the gains and dt, so I would expect scalar floats even when x is an array.
# LOOKS WRONG: update and batch_filter are described as performing a "g-h filter", but this class is a g-h-k filter and should also update ddx using k.
