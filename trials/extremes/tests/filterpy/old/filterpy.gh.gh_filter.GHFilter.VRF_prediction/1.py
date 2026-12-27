import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# Derivation of the expected values from the documented definition
#   VRF = VAR(x_{n+1,n}) / sigma^2
# where sigma^2 is the variance of the white measurement noise and the
# variance is taken at steady state.
#
# g-h filter, with p = predicted position, u = predicted velocity * dt,
# and residual r = z - p:
#   p' = p + u + (g + h) * r
#   u' = u + h * r
# Solving the steady-state covariance equations of this linear system gives
#   VRF_prediction = (2g^2 + 2h + gh) / (g * (4 - 2g - h))
# It is valid for stable gains: g > 0, h > 0, 4 - 2g - h > 0.


def make_filter(g, h, x=0.0, dx=0.0, dt=1.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


def variance_from_impulse_response(g, h, steps=5000):
    """For unit-variance white noise input, the output variance is the
    sum of the squared impulse response of the prediction."""
    p, u, total = 0.0, 0.0, 0.0
    for n in range(steps):
        z = 1.0 if n == 0 else 0.0
        r = z - p
        p, u = p + u + (g + h) * r, u + h * r
        total += p * p
    return total


@pytest.mark.parametrize(
    "g, h, expected",
    [
        # (2*.64 + .4 + .16) / (.8 * (4 - 1.6 - .2)) = 1.84 / 1.76
        (0.8, 0.2, 1.84 / 1.76),
        # (2*.25 + .2 + .05) / (.5 * (4 - 1 - .1)) = 0.75 / 1.45
        (0.5, 0.1, 0.75 / 1.45),
        # (2*.04 + .04 + .004) / (.2 * (4 - .4 - .02)) = 0.124 / 0.716
        (0.2, 0.02, 0.124 / 0.716),
        # (2*1 + 1 + .5) / (1 * (4 - 2 - .5)) = 3.5 / 1.5
        (1.0, 0.5, 3.5 / 1.5),
    ],
)
def test_vrf_prediction_known_values(g, h, expected):
    assert make_filter(g, h).VRF_prediction() == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "g, h",
    [(0.05, 0.001), (0.3, 0.05), (0.6, 0.6), (0.9, 0.1), (1.2, 0.4)],
)
def test_vrf_prediction_matches_noise_propagation(g, h):
    expected = variance_from_impulse_response(g, h)
    assert make_filter(g, h).VRF_prediction() == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("dt", [0.1, 1.0, 5.0])
def test_vrf_prediction_does_not_depend_on_time_step(dt):
    # same gains as above: 0.75 / 1.45
    f = make_filter(0.5, 0.1, dt=dt)
    assert f.VRF_prediction() == pytest.approx(0.75 / 1.45, rel=1e-10)


def test_vrf_prediction_does_not_depend_on_initial_state():
    # 0.75 / 1.45
    f = make_filter(0.5, 0.1, x=100.0, dx=-7.0)
    assert f.VRF_prediction() == pytest.approx(0.75 / 1.45, rel=1e-10)


def test_vrf_prediction_with_array_state():
    # the gains are scalars, so the ratio is the same: 0.75 / 1.45
    f = make_filter(0.5, 0.1, x=np.array([0.0, 1.0]), dx=np.array([0.0, 0.0]))
    np.testing.assert_allclose(f.VRF_prediction(), 0.75 / 1.45, rtol=1e-10)


def test_vrf_prediction_does_not_change_filter_state():
    f = make_filter(0.5, 0.1, x=3.0, dx=2.0)
    first = f.VRF_prediction()
    second = f.VRF_prediction()
    assert first == second
    assert f.x == 3.0
    assert f.dx == 2.0
    assert f.g == 0.5
    assert f.h == 0.1


# LOOKS WRONG: the class parameters describe x0, "order > 0" and x[2] for order 2 filters; I would expect only position x and derivative dx, because a g-h filter has no order argument or second derivative.
# LOOKS WRONG: the class example `f.update(array([2,4])` is missing a closing parenthesis; I would expect `f.update(array([2,4]))`, because as written it is a syntax error.
