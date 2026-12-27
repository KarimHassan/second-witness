import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# VRF_prediction = VAR(x_{n+1,n}) / sigma^2, where sigma^2 is the variance of
# white measurement noise, taken in steady state.
#
# The filter recursion (consistent with the class examples) is
#   p = x + dt*dx;  y = z - p;  x = p + g*y;  dx = dx + h*y/dt
# Solving for the steady-state variance of the prediction p gives
#   VRF = (2g^2 + 2h + g*h) / (g * (4 - 2g - h))


def make(g, h, x=0.0, dx=0.0, dt=1.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "g, h, expected",
    [
        # (2*.64 + .4 + .16) / (.8 * (4 - 1.6 - .2)) = 1.84 / 1.76
        (0.8, 0.2, 1.84 / 1.76),
        # (2*.25 + .2 + .05) / (.5 * (4 - 1 - .1)) = .75 / 1.45
        (0.5, 0.1, 0.75 / 1.45),
        # (2*.04 + .04 + .004) / (.2 * (4 - .4 - .02)) = .124 / .716
        (0.2, 0.02, 0.124 / 0.716),
        # (2 + 2 + 1) / (1 * (4 - 2 - 1)) = 5; prediction is 2*z_n - z_(n-1)
        (1.0, 1.0, 5.0),
    ],
)
def test_vrf_prediction_ordinary_gains(g, h, expected):
    check(make(g, h).VRF_prediction(), expected)


def test_vrf_prediction_matches_impulse_response_definition():
    # For white noise, VAR(prediction) / sigma^2 is the sum of the squared
    # impulse response from the measurements to the prediction.
    g, h = 0.6, 0.15
    x, dx = 0.0, 0.0
    total = 0.0
    for n in range(2000):
        z = 1.0 if n == 0 else 0.0
        y = z - (x + dx)
        x = x + dx + g * y
        dx = dx + h * y
        total += (x + dx) ** 2

    check(make(g, h).VRF_prediction(), total)


def test_vrf_prediction_very_small_result():
    g, h = 1e-12, 1e-24
    # num = 2e-24 + 2e-24 + 1e-36, about 4e-24
    # den = 1e-12 * (4 - 2e-12 - 1e-24), about 4e-12
    # ratio is about 1e-12
    expected = (2 * g**2 + 2 * h + g * h) / (g * (4 - 2 * g - h))
    check(make(g, h).VRF_prediction(), expected)


def test_vrf_prediction_very_large_result():
    g, h = 1e-12, 0.1
    # num = 2e-24 + 0.2 + 1e-13, about 0.2
    # den = 1e-12 * (4 - 2e-12 - 0.1), about 3.9e-12
    # ratio is about 5.128e10
    expected = (2 * g**2 + 2 * h + g * h) / (g * (4 - 2 * g - h))
    check(make(g, h).VRF_prediction(), expected)


@pytest.mark.parametrize(
    "x, dx, dt",
    [
        (1e12, -1e12, 1e-12),
        (1e-12, 1e-12, 1e12),
        (np.array([0.0, 1.0]), np.array([0.0, 0.0]), 1.0),
    ],
)
def test_vrf_prediction_independent_of_state_and_time_step(x, dx, dt):
    # A variance ratio depends only on the gains: 1.84 / 1.76
    f = make(0.8, 0.2, x=x, dx=dx, dt=dt)
    check(f.VRF_prediction(), 1.84 / 1.76)


def test_vrf_prediction_second_call_after_changing_g():
    f = make(0.8, 0.2)
    # 1.84 / 1.76
    check(f.VRF_prediction(), 1.84 / 1.76)
    f.g = 0.5
    # (.5 + .4 + .1) / (.5 * (4 - 1 - .2)) = 1.0 / 1.4
    check(f.VRF_prediction(), 1.0 / 1.4)


def test_vrf_prediction_second_call_after_changing_h():
    f = make(0.5, 0.2)
    # 1.0 / 1.4
    check(f.VRF_prediction(), 1.0 / 1.4)
    f.h = 0.1
    # .75 / 1.45
    check(f.VRF_prediction(), 0.75 / 1.45)


def test_vrf_prediction_unchanged_by_measurement_update():
    f = make(0.8, 0.2)
    check(f.VRF_prediction(), 1.84 / 1.76)
    f.update(z=100.0)
    # gains are unchanged, so the ratio is still 1.84 / 1.76
    check(f.VRF_prediction(), 1.84 / 1.76)


# LOOKS WRONG: the class docs call x[0], x[1], x[2] the value and its derivatives and mention "order > 0", I would expect x to hold only values with derivatives in dx, since there is a separate dx, no order parameter, and the array example treats elements as independent variables.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis, I would expect `f.update(array([2,4]))`.
