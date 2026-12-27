import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# VRF is defined as VAR(estimate) / VAR(measurement noise). The steady state is
# used here. The documented examples fix the recursion:
#     x_new  = (1-g)*(x + dt*dx) + g*z
#     dx_new = dx + (h/dt)*(z - x - dt*dx)
# With white measurement noise, the steady-state covariance P of (x, dx) solves
# P = A P A' + B B'. Solving it gives
#     vrf_x  = (2g^2 + h(2 - 3g)) / (g(4 - 2g - h))
#     vrf_dx = 2h^2 / (dt^2 g(4 - 2g - h))


def make_filter(g, h, dt, x=0.0, dx=0.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def check(got, expected):
    assert len(got) == 2
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-6, atol=0)
    np.testing.assert_allclose(got[1], expected[1], rtol=1e-6, atol=0)


def test_vrf_typical_gains():
    # D = 0.8*(4 - 1.6 - 0.2) = 1.76
    # vrf_x  = (2*0.64 + 0.2*(2 - 2.4)) / D = 1.2/1.76 = 15/22
    # vrf_dx = 2*0.04 / (1 * 1.76) = 1/22
    check(make_filter(0.8, 0.2, 1.0).VRF(), (15 / 22, 1 / 22))


def test_vrf_non_unit_time_step():
    # D = 0.5*(4 - 1 - 0.1) = 1.45
    # vrf_x  = (2*0.25 + 0.1*(2 - 1.5)) / D = 0.55/1.45 = 11/29
    # vrf_dx = 2*0.01 / (4 * 1.45) = 1/290
    check(make_filter(0.5, 0.1, 2.0).VRF(), (11 / 29, 1 / 290))


def test_vrf_unit_gains():
    # x = z_n, so VAR(x) = sigma^2 and vrf_x = 1
    # dx = z_n - z_(n-1), so VAR(dx) = 2 sigma^2 and vrf_dx = 2
    check(make_filter(1.0, 1.0, 1.0).VRF(), (1.0, 2.0))


@pytest.mark.parametrize("g, h, dt", [
    (0.8, 0.2, 1.0),
    (0.5, 0.1, 2.0),
    (0.3, 0.05, 0.1),
])
def test_vrf_matches_impulse_response_of_filter(g, h, dt):
    # For a linear filter driven by white noise,
    # VAR(output) / sigma^2 = sum of the squared impulse response.
    f = make_filter(g, h, dt)
    sum_x = 0.0
    sum_dx = 0.0
    z = 1.0
    for _ in range(2000):
        f.update(z)
        sum_x += f.x ** 2
        sum_dx += f.dx ** 2
        z = 0.0

    check(make_filter(g, h, dt).VRF(), (sum_x, sum_dx))


def test_vrf_very_small_time_step_gives_very_large_derivative_vrf():
    # vrf_x does not depend on dt: 15/22
    # vrf_dx = (1/22) / (1e-12)^2 = 1e24/22
    check(make_filter(0.8, 0.2, 1e-12).VRF(), (15 / 22, 1e24 / 22))


def test_vrf_very_large_time_step_gives_very_small_derivative_vrf():
    # vrf_x does not depend on dt: 15/22
    # vrf_dx = (1/22) / (1e12)^2 = 1e-24/22
    check(make_filter(0.8, 0.2, 1e12).VRF(), (15 / 22, 1e-24 / 22))


def test_vrf_very_small_gains():
    # g = 1e-12, h = 1e-24, dt = 1; D = g*(4 - 2g - h), about 4e-12
    # vrf_x  = (2e-24 + 1e-24*(2 - 3e-12)) / D
    # vrf_dx = 2e-48 / D
    g, h = 1e-12, 1e-24
    d = g * (4 - 2 * g - h)
    expected_x = (2 * g**2 + h * (2 - 3 * g)) / d  # about 1e-12
    expected_dx = 2 * h**2 / d                     # about 5e-37
    check(make_filter(g, h, 1.0).VRF(), (expected_x, expected_dx))


def test_vrf_independent_of_state_values():
    # VRF is normalized by the noise variance, so x and dx do not enter it.
    f = make_filter(0.8, 0.2, 1.0, x=1e12, dx=-5e9)
    check(f.VRF(), (15 / 22, 1 / 22))


def test_vrf_unchanged_by_updates():
    f = make_filter(0.8, 0.2, 1.0)
    f.VRF()
    f.update(3.0)
    f.update(-7.0)
    # Gains and dt are unchanged, so the result is still 15/22 and 1/22.
    check(f.VRF(), (15 / 22, 1 / 22))


def test_vrf_second_call_after_changing_gains():
    f = make_filter(0.8, 0.2, 2.0)
    # vrf_x = 15/22, vrf_dx = (1/22)/4 = 1/88
    check(f.VRF(), (15 / 22, 1 / 88))
    f.g = 0.5
    f.h = 0.1
    # Same arithmetic as the g=0.5, h=0.1, dt=2 case: 11/29 and 1/290
    check(f.VRF(), (11 / 29, 1 / 290))


def test_vrf_second_call_after_changing_time_step():
    f = make_filter(0.8, 0.2, 1.0)
    check(f.VRF(), (15 / 22, 1 / 22))
    f.dt = 10.0
    # vrf_x = 15/22, vrf_dx = (1/22)/100 = 1/2200
    check(f.VRF(), (15 / 22, 1 / 2200))


# LOOKS WRONG: the VRF docstring describes a VRF for ddx, I would expect only x and dx, because a g-h filter has no second derivative state and Returns lists two values.
# LOOKS WRONG: the class example `f.update(array([2,4])` is missing a closing parenthesis, I would expect `f.update(array([2,4]))`, because it is a syntax error as written.
