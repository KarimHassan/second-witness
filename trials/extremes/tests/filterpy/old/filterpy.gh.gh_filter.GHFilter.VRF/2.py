import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter


# VRF is VAR(estimate) / VAR(measurement noise). For a linear filter driven by
# white noise, this is the steady-state variance with unit-variance input.
#
# g-h recursion (it reproduces the documented update examples):
#   x_new  = (1-g)*x + (1-g)*dt*dx + g*z
#   dx_new = -(h/dt)*x + (1-h)*dx + (h/dt)*z
# With s = [x, dx] and s_new = A s + B z, the steady-state covariance solves
#   P = A P A' + B B'
def _variance_from_definition(g, h, dt):
    A = np.array([[1.0 - g, (1.0 - g) * dt],
                  [-h / dt, 1.0 - h]])
    B = np.array([[g], [h / dt]])
    vec_p = np.linalg.solve(np.eye(4) - np.kron(A, A), (B @ B.T).reshape(4))
    P = vec_p.reshape(2, 2)
    return P[0, 0], P[1, 1]


def _make(g, h, dt, x=0.0, dx=0.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def test_vrf_returns_two_values():
    result = _make(0.8, 0.2, 1.0).VRF()
    assert len(result) == 2  # documented: vrf_x, vrf_dx


@pytest.mark.parametrize("dt, expected_dx", [
    (1.0, 2.0),   # (1^2 + (-1)^2) / 1.0^2 = 2
    (0.5, 8.0),   # (1^2 + (-1)^2) / 0.5^2 = 8
    (2.0, 0.5),   # (1^2 + (-1)^2) / 2.0^2 = 0.5
])
def test_vrf_unit_gains(dt, expected_dx):
    # g=1, h=1: x_n = z_n and dx_n = (z_n - z_{n-1}) / dt
    vrf_x, vrf_dx = _make(1.0, 1.0, dt).VRF()
    assert vrf_x == pytest.approx(1.0)  # VAR(z_n) / sigma^2 = 1
    assert vrf_dx == pytest.approx(expected_dx)


def test_vrf_g_one_h_half():
    # g=1: x_n = z_n. dx_n = 0.5*dx_{n-1} + 0.5*(z_n - z_{n-1})
    # impulse response of dx: 0.5, -0.25, -0.125, -0.0625, ...
    vrf_x, vrf_dx = _make(1.0, 0.5, 1.0).VRF()
    assert vrf_x == pytest.approx(1.0)  # VAR(z_n) / sigma^2 = 1
    # 0.5^2 + 0.25^2 / (1 - 0.5^2) = 0.25 + 1/12 = 1/3
    assert vrf_dx == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize("g, h", [
    (0.8, 0.2),
    (0.5, 0.1),
    (0.2, 0.02),
    (0.05, 0.001),
    (1.2, 0.6),
])
@pytest.mark.parametrize("dt", [0.1, 1.0, 2.5])
def test_vrf_matches_normalized_steady_state_variance(g, h, dt):
    # expected = diagonal of P solving P = A P A' + B B' (sigma^2 = 1)
    expected_x, expected_dx = _variance_from_definition(g, h, dt)
    vrf_x, vrf_dx = _make(g, h, dt).VRF()
    assert vrf_x == pytest.approx(expected_x, rel=1e-8)
    assert vrf_dx == pytest.approx(expected_dx, rel=1e-8)


@pytest.mark.parametrize("g, h, dt", [
    (0.8, 0.2, 1.0),
    (0.5, 0.1, 0.5),
    (0.3, 0.05, 3.0),
])
def test_vrf_agrees_with_impulse_response_of_update(g, h, dt):
    f = _make(g, h, dt)
    vrf_x, vrf_dx = f.VRF()

    sum_x = 0.0
    sum_dx = 0.0
    for n in range(3000):
        f.update(1.0 if n == 0 else 0.0)
        sum_x += f.x ** 2
        sum_dx += f.dx ** 2

    # white noise, unit variance: VAR = sum of squared impulse response
    assert vrf_x == pytest.approx(sum_x, rel=1e-8)
    assert vrf_dx == pytest.approx(sum_dx, rel=1e-8)


def test_vrf_independent_of_filter_state():
    # variance of a linear filter depends on gains and dt, not on the state
    base = _make(0.6, 0.1, 1.0).VRF()
    other = _make(0.6, 0.1, 1.0, x=100.0, dx=-7.0).VRF()
    assert other[0] == pytest.approx(base[0])
    assert other[1] == pytest.approx(base[1])


# LOOKS WRONG: the VRF docstring covers x, dx and ddx and gives a ddx formula, but I would expect only x and dx, because a g-h filter has no ddx state and Returns lists two values.
# LOOKS WRONG: the class docstring says x[1] and x[2] hold derivatives, but I would expect x to hold only tracked values, because dx is a separate argument and the array example treats elements as independent variables.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis, so I would expect `f.update(array([2,4]))`, because as written it is a syntax error.
