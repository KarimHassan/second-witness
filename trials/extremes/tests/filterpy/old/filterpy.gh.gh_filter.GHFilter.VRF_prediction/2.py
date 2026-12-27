import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# VRF_prediction = VAR(x_{n+1,n}) / sigma^2, where sigma^2 is the variance of
# the measurement noise. The filter is linear, so for white measurement noise
# this ratio is the sum of the squared impulse response of the one-step
# prediction.
#
# g-h recursion (it reproduces the class docstring examples):
#   prior = x + dx*dt
#   y     = z - prior
#   x     = prior + g*y
#   dx    = dx + h*y/dt
#   next prediction = x + dx*dt


def variance_ratio_from_definition(g, h, dt, steps=3000):
    """Sum of squared prediction responses to a single unit measurement."""
    x, dx, total = 0.0, 0.0, 0.0
    for n in range(steps):
        z = 1.0 if n == 0 else 0.0
        prior = x + dx * dt
        y = z - prior
        x = prior + g * y
        dx = dx + h * y / dt
        total += (x + dx * dt) ** 2
    return total


def make_filter(g, h, dt=1.0, x=0.0, dx=0.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def test_g_one_h_one_gives_five():
    # x_n = z_n and dx_n = (z_n - z_{n-1})/dt
    # prediction = 2*z_n - z_{n-1}, so VRF = 2^2 + (-1)^2 = 5
    f = make_filter(g=1.0, h=1.0)
    assert f.VRF_prediction() == pytest.approx(5.0)


def test_g_one_h_half_gives_seven_thirds():
    # impulse response of the prediction: 1.5, -0.25, -0.125, -0.0625, ...
    # VRF = 1.5^2 + 0.25^2 / (1 - 0.5^2) = 2.25 + 1/12 = 7/3
    f = make_filter(g=1.0, h=0.5)
    assert f.VRF_prediction() == pytest.approx(7.0 / 3.0)


def test_g_one_h_zero_passes_noise_through():
    # prediction = z_n, so VRF = 1^2 = 1
    f = make_filter(g=1.0, h=0.0)
    assert f.VRF_prediction() == pytest.approx(1.0)


def test_g_half_h_zero_is_exponential_smoother():
    # impulse response: 0.5, 0.25, 0.125, ...
    # VRF = 0.25 / (1 - 0.25) = 1/3
    f = make_filter(g=0.5, h=0.0)
    assert f.VRF_prediction() == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize(
    "g, h",
    [
        (0.8, 0.2),
        (0.5, 0.1),
        (0.2, 0.02),
        (0.9, 0.6),
        (0.6, 0.6),
        (1.2, 0.5),
    ],
)
def test_matches_definition_for_stable_gains(g, h):
    # expected = sum over n of (prediction response at n to a unit impulse)^2
    expected = variance_ratio_from_definition(g, h, dt=1.0)
    f = make_filter(g=g, h=h)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("dt", [0.1, 2.0, 10.0])
def test_time_step_matches_definition(dt):
    # dx scales as 1/dt and is multiplied by dt in the prediction,
    # so the sum of squares is the same for every dt
    expected = variance_ratio_from_definition(0.8, 0.2, dt=dt)
    f = make_filter(g=0.8, h=0.2, dt=dt)
    assert f.VRF_prediction() == pytest.approx(expected, rel=1e-9)


def test_independent_of_initial_state():
    # impulse response for g=1, h=1 is (2, -1): 4 + 1 = 5, whatever x and dx are
    f = make_filter(g=1.0, h=1.0, x=100.0, dx=-7.0)
    assert f.VRF_prediction() == pytest.approx(5.0)


def test_unchanged_after_processing_measurements():
    # the gains stay at g=1, h=1, so VRF stays 4 + 1 = 5
    f = make_filter(g=1.0, h=1.0)
    for z in [1.0, 3.0, 2.0]:
        f.update(z)
    assert f.VRF_prediction() == pytest.approx(5.0)


def test_array_state_gives_same_factor():
    # the factor is normalized by the noise variance: 4 + 1 = 5
    f = make_filter(g=1.0, h=1.0, x=np.array([0.0, 1.0]), dx=np.array([0.0, 0.0]))
    np.testing.assert_allclose(f.VRF_prediction(), 5.0)


# LOOKS WRONG: the class docstring says x[2] is the second derivative "for order 2 filters" and higher terms default to 0.0 by "order", I would expect only x and dx, because a g-h filter is first order and the constructor takes no order.
# LOOKS WRONG: the example `f.update(array([2,4])` is missing a closing parenthesis, I would expect `f.update(array([2,4]))`, because as written it is a syntax error.
