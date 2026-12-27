import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter

# VRF = VAR(estimate) / VAR(measurement noise), for white noise at steady state.
# The g-h-k recursion of the cited source (Brookner), with T = dt, is
#   prediction: xp = x + T*dx + T^2/2*ddx,  dxp = dx + T*ddx,  ddxp = ddx
#   residual:   y = z - xp
#   update:     x = xp + g*y,  dx = dxp + h/T*y,  ddx = ddxp + 2k/T^2*y


def make(g, h, k, dt):
    return GHKFilter(x=0.0, dx=0.0, ddx=0.0, dt=dt, g=g, h=h, k=k)


def expected_vrf(g, h, k, dt):
    # In state-space form s_n = A s_(n-1) + K z_n, so for unit-variance noise
    # P = A P A' + K K', which gives vec(P) = (I - A(x)A)^-1 vec(K K').
    # Solve at T = 1, then restore units: dx scales as 1/T^2, ddx as 1/T^4.
    F = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    K = np.array([g, h, 2.0 * k])
    A = F - np.outer(K, F[0])
    P = np.linalg.solve(np.eye(9) - np.kron(A, A), np.outer(K, K).ravel())
    P = P.reshape(3, 3)
    return np.array([P[0, 0], P[1, 1] / dt**2, P[2, 2] / dt**4])


# With g=1, h=1.5, k=0.5 the filter fits a parabola through the last 3 samples:
#   x   = z0
#   dx  = (3*z0 - 4*z1 + z2) / (2*T)
#   ddx = (z0 - 2*z1 + z2) / T^2
# Each VRF is the sum of the squared weights.

def test_three_point_gains_unit_dt():
    expected = [
        1.0,  # 1^2
        6.5,  # (3^2 + 4^2 + 1^2) / 2^2 = 26/4
        6.0,  # 1^2 + 2^2 + 1^2
    ]
    np.testing.assert_allclose(make(1.0, 1.5, 0.5, 1.0).VRF(), expected, rtol=1e-6)


def test_three_point_gains_non_unit_dt():
    expected = [
        1.0,    # independent of T
        1.625,  # 6.5 / 2^2
        0.375,  # 6 / 2^4
    ]
    np.testing.assert_allclose(make(1.0, 1.5, 0.5, 2.0).VRF(), expected, rtol=1e-6)


def test_very_large_dt_gives_very_small_derivative_vrfs():
    expected = [
        1.0,      # independent of T
        6.5e-24,  # 6.5 / (1e12)^2
        6.0e-48,  # 6 / (1e12)^4
    ]
    np.testing.assert_allclose(
        make(1.0, 1.5, 0.5, 1e12).VRF(), expected, rtol=1e-6, atol=0)


def test_very_small_dt_gives_very_large_derivative_vrfs():
    expected = [
        1.0,     # independent of T
        6.5e24,  # 6.5 / (1e-12)^2
        6.0e48,  # 6 / (1e-12)^4
    ]
    np.testing.assert_allclose(
        make(1.0, 1.5, 0.5, 1e-12).VRF(), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("g, h, k, dt", [
    (0.5, 0.4, 0.1, 1.0),
    (0.5, 0.4, 0.1, 0.1),
    (0.8, 0.5, 0.1, 3.0),
])
def test_general_gains_match_steady_state_variance(g, h, k, dt):
    # diag of P = A P A' + K K', scaled by 1, 1/dt^2, 1/dt^4
    np.testing.assert_allclose(
        make(g, h, k, dt).VRF(), expected_vrf(g, h, k, dt), rtol=1e-6, atol=0)


def test_vrf_matches_impulse_response_of_update():
    # For white noise, VAR(out)/VAR(in) = sum of squared impulse response.
    g, h, k, dt = 0.5, 0.4, 0.1, 0.5
    f = make(g, h, k, dt)
    total = np.zeros(3)
    for n in range(1000):
        f.update(1.0 if n == 0 else 0.0)
        total += np.array([f.x, f.dx, f.ddx], dtype=float) ** 2

    np.testing.assert_allclose(
        make(g, h, k, dt).VRF(), total, rtol=1e-6, atol=0)


def test_second_call_after_changing_dt():
    f = make(1.0, 1.5, 0.5, 1.0)
    f.VRF()
    f.dt = 2.0
    # [1, 6.5/2^2, 6/2^4]
    np.testing.assert_allclose(f.VRF(), [1.0, 1.625, 0.375], rtol=1e-6)


def test_second_call_after_changing_gains():
    f = make(0.5, 0.4, 0.1, 1.0)
    f.VRF()
    f.g, f.h, f.k = 1.0, 1.5, 0.5
    # three-point weights at T=1: [1, 26/4, 1+4+1]
    np.testing.assert_allclose(f.VRF(), [1.0, 6.5, 6.0], rtol=1e-6)


def test_vrf_does_not_depend_on_filter_state():
    f = make(1.0, 1.5, 0.5, 1.0)
    f.VRF()
    f.update(1234.5)
    # noise gain depends only on g, h, k, dt: [1, 26/4, 6]
    np.testing.assert_allclose(f.VRF(), [1.0, 6.5, 6.0], rtol=1e-6)

# LOOKS WRONG: the return values are "type(x)", I would expect scalars set by g, h, k and dt, because a variance ratio does not depend on the type or value of the state x.
# LOOKS WRONG: VRF is "as given in the equations below", I would expect expressions in g, h, k and dt, because the equations shown only define VRF as a variance ratio and give no way to calculate it.
