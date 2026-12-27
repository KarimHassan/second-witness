import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# VRF = steady-state VAR(estimate_{n,n}) / VAR(measurement noise), with white noise.
# For the g-h recursion
#   p = x + dx*dt;  y = z - p;  x = p + g*y;  dx = dx + h*y/dt
# the solution of the steady-state covariance equations is
#   vrf_x  = (2g^2 + 2h - 3gh) / (g(4 - 2g - h))
#   vrf_dx = 2h^2 / (dt^2 g(4 - 2g - h))


def make(g=0.8, h=0.2, dt=1.0, x=0.0, dx=0.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def check(got, expected):
    assert len(got) == 2
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-6, atol=0)
    np.testing.assert_allclose(got[1], expected[1], rtol=1e-6, atol=0)


def test_vrf_typical_gains():
    # den = 0.8*(4 - 1.6 - 0.2) = 1.76
    # vrf_x = (1.28 + 0.4 - 0.48)/1.76 = 1.2/1.76
    # vrf_dx = 2*0.04/1.76 = 0.08/1.76
    check(make().VRF(), (1.2 / 1.76, 0.08 / 1.76))


def test_vrf_derivative_scales_with_time_step():
    # den = 0.5*(4 - 1 - 0.1) = 1.45
    # vrf_x = (0.5 + 0.2 - 0.15)/1.45 = 0.55/1.45
    # vrf_dx = 2*0.01/(0.25^2 * 1.45) = 0.02/(0.0625*1.45)
    check(make(g=0.5, h=0.1, dt=0.25).VRF(),
          (0.55 / 1.45, 0.02 / (0.0625 * 1.45)))


def test_vrf_unit_gains_is_raw_measurement_and_difference():
    # x = z, so vrf_x = 1
    # dx = (z_n - z_{n-1})/2, so vrf_dx = (1 + 1)/2^2 = 0.5
    check(make(g=1.0, h=1.0, dt=2.0).VRF(), (1.0, 0.5))


def test_vrf_matches_sum_of_squared_impulse_response():
    # For white noise, VAR(output)/VAR(input) = sum of squared impulse response
    g, h, dt = 0.6, 0.15, 0.5
    x = dx = 0.0
    sum_x = sum_dx = 0.0
    for n in range(2000):
        z = 1.0 if n == 0 else 0.0
        p = x + dx * dt
        y = z - p
        x = p + g * y
        dx = dx + h * y / dt
        sum_x += x * x
        sum_dx += dx * dx
    check(make(g=g, h=h, dt=dt).VRF(), (sum_x, sum_dx))


def test_vrf_very_small_time_step_gives_very_large_derivative_vrf():
    # vrf_x does not depend on dt: 1.2/1.76
    # vrf_dx = 0.08/(1.76 * (1e-12)^2) = (0.08/1.76)*1e24
    check(make(dt=1e-12).VRF(), (1.2 / 1.76, (0.08 / 1.76) * 1e24))


def test_vrf_very_large_time_step_gives_very_small_derivative_vrf():
    # vrf_x = 1.2/1.76
    # vrf_dx = 0.08/(1.76 * (1e12)^2) = (0.08/1.76)*1e-24
    check(make(dt=1e12).VRF(), (1.2 / 1.76, (0.08 / 1.76) * 1e-24))


def test_vrf_very_small_gains():
    g, h = 1e-12, 1e-24
    # den = g(4 - 2g - h), about 4e-12
    # vrf_x = (2e-24 + 2e-24 - 3e-36)/den, about 1e-12
    # vrf_dx = 2e-48/den, about 5e-37
    den = g * (4 - 2 * g - h)
    check(make(g=g, h=h).VRF(),
          ((2 * g**2 + 2 * h - 3 * g * h) / den, 2 * h**2 / den))


@pytest.mark.parametrize("x, dx", [
    (1e12, -1e12),
    (1e-12, 1e-12),
    (np.array([0.0, 1.0]), np.array([0.0, 0.0])),
])
def test_vrf_does_not_depend_on_state(x, dx):
    # same as typical gains: 1.2/1.76 and 0.08/1.76
    check(make(x=x, dx=dx).VRF(), (1.2 / 1.76, 0.08 / 1.76))


@pytest.mark.parametrize("name, value, expected", [
    # g=0.5: den = 0.5*2.8 = 1.4; x = (0.5+0.4-0.3)/1.4; dx = 0.08/1.4
    ("g", 0.5, (0.6 / 1.4, 0.08 / 1.4)),
    # h=0.1: den = 0.8*2.3 = 1.84; x = (1.28+0.2-0.24)/1.84; dx = 0.02/1.84
    ("h", 0.1, (1.24 / 1.84, 0.02 / 1.84)),
    # dt=10: x = 1.2/1.76; dx = 0.08/(1.76*100)
    ("dt", 10.0, (1.2 / 1.76, 0.08 / 176.0)),
])
def test_vrf_second_call_uses_changed_setting(name, value, expected):
    f = make()
    check(f.VRF(), (1.2 / 1.76, 0.08 / 1.76))
    setattr(f, name, value)
    check(f.VRF(), expected)


def test_vrf_repeated_call_after_update_is_unchanged():
    f = make()
    first = f.VRF()
    f.update(z=5.0)
    # gains and dt are unchanged: 1.2/1.76 and 0.08/1.76
    check(f.VRF(), (1.2 / 1.76, 0.08 / 1.76))
    check(first, (1.2 / 1.76, 0.08 / 1.76))


# LOOKS WRONG: VRF docstring describes x, dx and ddx and gives a ddx equation, expected only x and dx, because a g-h filter has no second derivative and Returns lists two values.
# LOOKS WRONG: VRF denominators are written as sigma^2_x, expected the measurement noise variance to be named explicitly, because sigma^2_x reads as the variance of the state itself.
# LOOKS WRONG: class docstring says x[1] and x[2] hold derivatives and refers to "order", expected derivatives in dx only, because dx is a separate parameter and the array example treats x elements as independent variables.
# LOOKS WRONG: class example `f.update(array([2,4])` is missing a closing parenthesis, expected `f.update(array([2,4]))`, because it is a syntax error as written.
