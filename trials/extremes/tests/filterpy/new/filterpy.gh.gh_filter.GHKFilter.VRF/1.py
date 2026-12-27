import numpy as np
import pytest

from filterpy.gh.gh_filter import GHKFilter


# VRF = VAR(estimate) / VAR(measurement noise) in steady state.
# The filter is the g-h-k filter of the cited source (Brookner), with T = dt:
#   prediction:  xp = x + T*dx + T^2/2*ddx,  dxp = dx + T*ddx,  ddxp = ddx
#   update:      x = xp + g*y,  dx = dxp + h/T*y,  ddx = ddxp + 2k/T^2*y
#   residual:    y = z - xp


def expected_vrf(g, h, k, dt):
    """Steady-state output variance for unit-variance white measurement noise."""
    # Normalized state s = [x, T*dx, T^2*ddx], so that s = A*s_prev + K*z
    F = np.array([[1.0, 1.0, 0.5],
                  [0.0, 1.0, 1.0],
                  [0.0, 0.0, 1.0]])
    K = np.array([g, h, 2.0 * k])
    H = np.array([1.0, 0.0, 0.0])
    A = (np.eye(3) - np.outer(K, H)) @ F
    # Covariance satisfies P = A P A' + K K'
    P = np.linalg.solve(np.eye(9) - np.kron(A, A),
                        np.outer(K, K).ravel()).reshape(3, 3)
    return np.array([P[0, 0], P[1, 1] / dt**2, P[2, 2] / dt**4])


def make(g, h, k, dt, x=0.0, dx=0.0, ddx=0.0):
    return GHKFilter(x=x, dx=dx, ddx=ddx, dt=dt, g=g, h=h, k=k)


def check(got, expected):
    assert len(got) == 3
    np.testing.assert_allclose(np.array(got, dtype=float), expected,
                               rtol=1e-6, atol=0)


# With g=1, h=1.5, k=0.5 the filter settles in three samples to the quadratic
# through the last three measurements:
#   x   = z0
#   dx  = (3*z0 - 4*z1 + z2) / (2T)
#   ddx = (z0 - 2*z1 + z2) / T^2
# so the VRFs are the sums of the squared weights.

def test_three_point_filter_unit_time_step():
    f = make(g=1.0, h=1.5, k=0.5, dt=1.0)
    expected = [1.0,   # 1^2
                6.5,   # (9 + 16 + 1) / 4
                6.0]   # 1 + 4 + 1
    check(f.VRF(), expected)


def test_three_point_filter_non_unit_time_step():
    f = make(g=1.0, h=1.5, k=0.5, dt=2.0)
    expected = [1.0,     # 1
                1.625,   # 6.5 / 2^2
                0.375]   # 6 / 2^4
    check(f.VRF(), expected)


def test_three_point_filter_very_small_time_step_gives_very_large_vrf():
    f = make(g=1.0, h=1.5, k=0.5, dt=1e-11)
    expected = [1.0,      # 1
                6.5e22,   # 6.5 / (1e-11)^2
                6.0e44]   # 6 / (1e-11)^4
    check(f.VRF(), expected)


def test_three_point_filter_very_large_time_step_gives_very_small_vrf():
    f = make(g=1.0, h=1.5, k=0.5, dt=1e11)
    expected = [1.0,       # 1
                6.5e-22,   # 6.5 / (1e11)^2
                6.0e-44]   # 6 / (1e11)^4
    check(f.VRF(), expected)


# Critically damped gains for a discount factor theta:
#   g = 1 - theta^3, h = 1.5*(1 - theta^2)*(1 - theta), k = 0.5*(1 - theta)^3

@pytest.mark.parametrize("g, h, k, dt", [
    (0.875, 0.5625, 0.0625, 1.0),   # theta = 0.5
    (0.875, 0.5625, 0.0625, 0.1),   # theta = 0.5
    (0.488, 0.108, 0.004, 1.0),     # theta = 0.8
    (0.488, 0.108, 0.004, 5.0),     # theta = 0.8
    (0.5, 0.2, 0.02, 0.5),
])
def test_matches_steady_state_variance(g, h, k, dt):
    # expected values: solution of P = A P A' + K K' (see expected_vrf)
    check(make(g, h, k, dt).VRF(), expected_vrf(g, h, k, dt))


@pytest.mark.parametrize("dt", [1e-12, 1e12])
def test_general_gains_with_extreme_time_step(dt):
    # x: P00,  dx: P11 / dt^2,  ddx: P22 / dt^4
    check(make(0.5, 0.2, 0.02, dt).VRF(),
          expected_vrf(0.5, 0.2, 0.02, dt))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_vrf_does_not_depend_on_units_of_state(scale):
    f = make(g=1.0, h=1.5, k=0.5, dt=1.0,
             x=3.0 * scale, dx=2.0 * scale, ddx=1.0 * scale)
    # normalized by the noise variance, so independent of the state: 1, 6.5, 6
    check(f.VRF(), [1.0, 6.5, 6.0])


def test_second_call_returns_same_result():
    f = make(g=1.0, h=1.5, k=0.5, dt=2.0)
    check(f.VRF(), [1.0, 1.625, 0.375])
    check(f.VRF(), [1.0, 1.625, 0.375])


def test_second_call_after_changing_dt():
    f = make(g=1.0, h=1.5, k=0.5, dt=1.0)
    check(f.VRF(), [1.0, 6.5, 6.0])
    f.dt = 4.0
    # 1,  6.5 / 4^2 = 0.40625,  6 / 4^4 = 0.0234375
    check(f.VRF(), [1.0, 0.40625, 0.0234375])


@pytest.mark.parametrize("name, value", [
    ("g", 0.6),
    ("h", 0.3),
    ("k", 0.01),
])
def test_second_call_after_changing_one_gain(name, value):
    params = {"g": 0.5, "h": 0.2, "k": 0.02, "dt": 0.5}
    f = make(**params)
    check(f.VRF(), expected_vrf(**params))
    setattr(f, name, value)
    params[name] = value
    check(f.VRF(), expected_vrf(**params))


def test_second_call_after_update():
    f = make(g=1.0, h=1.5, k=0.5, dt=1.0)
    check(f.VRF(), [1.0, 6.5, 6.0])
    f.update(10.0)
    # the noise gain depends only on g, h, k and dt: 1, 6.5, 6
    check(f.VRF(), [1.0, 6.5, 6.0])


# LOOKS WRONG: the class says x[1] and x[2] hold the derivatives and are assumed 0.0 for a scalar x, I would expect x to hold only the tracked value, because dx and ddx are separate required arguments and attributes.
