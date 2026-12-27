import numpy as np
import pytest

from filterpy.gh.gh_filter import GHFilter

# Expected values follow from the documented definition
#     VRF = VAR(x_{n+1,n}) / sigma^2
# for the g-h recursion shown in the class examples, driven by independent
# measurement noise of variance sigma^2, in steady state:
#     prediction = x + dx*dt
#     y = z - prediction
#     x = prediction + g*y
#     dx = dx + h*y/dt
# The transfer function from z to the next prediction (dt cancels) is
#     ((g+h)q - g) / (q^2 + (g+h-2)q + (1-g))
# and the sum of its squared impulse response is
#     (2g^2 + 2h + g*h) / (g * (4 - 2g - h))


def make_filter(g, h, x=0.0, dx=0.0, dt=1.0):
    return GHFilter(x=x, dx=dx, dt=dt, g=g, h=h)


@pytest.mark.parametrize(
    "g, h, expected",
    [
        # (1.28 + 0.4 + 0.16) / (0.8 * (4 - 1.6 - 0.2)) = 1.84 / 1.76
        (0.8, 0.2, 1.84 / 1.76),
        # (0.5 + 0.2 + 0.05) / (0.5 * (4 - 1 - 0.1)) = 0.75 / 1.45
        (0.5, 0.1, 0.75 / 1.45),
        # (0.08 + 0.04 + 0.004) / (0.2 * (4 - 0.4 - 0.02)) = 0.124 / 0.716
        (0.2, 0.02, 0.124 / 0.716),
        # prediction = 2*z_n - z_{n-1}, so the variance is 4 + 1 = 5
        (1.0, 1.0, 5.0),
    ],
)
def test_vrf_prediction_ordinary_gains(g, h, expected):
    got = make_filter(g, h).VRF_prediction()

    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_vrf_prediction_very_small_result():
    got = make_filter(g=1e-12, h=1e-24).VRF_prediction()

    # (2e-24 + 2e-24 + 1e-36) / (1e-12 * (4 - 2e-12 - 1e-24)) ~= 1e-12
    np.testing.assert_allclose(got, 1e-12, rtol=1e-6, atol=0)


def test_vrf_prediction_very_large_result():
    got = make_filter(g=1e-12, h=1.0).VRF_prediction()

    # (2e-24 + 2 + 1e-12) / (1e-12 * (4 - 2e-12 - 1)) ~= 2 / 3e-12
    np.testing.assert_allclose(got, 2.0 / 3e-12, rtol=1e-6, atol=0)


@pytest.mark.parametrize("dt", [1e-12, 0.1, 1.0, 1e12])
def test_vrf_prediction_does_not_depend_on_dt_or_state(dt):
    f = make_filter(g=0.8, h=0.2, x=123.0, dx=-7.0, dt=dt)

    # a normalized variance of the noise response: 1.84 / 1.76
    np.testing.assert_allclose(f.VRF_prediction(), 1.84 / 1.76, rtol=1e-10)


def test_vrf_prediction_matches_impulse_response_of_the_filter():
    g, h, dt = 0.5, 0.1, 0.25
    f = make_filter(g, h, dt=dt)

    total = 0.0
    for n in range(500):
        f.update(1.0 if n == 0 else 0.0)
        total += (f.x + f.dx * f.dt) ** 2

    # the variance ratio for white noise is the sum of the squared impulse
    # response: 0.75 / 1.45
    np.testing.assert_allclose(total, 0.75 / 1.45, rtol=1e-10)
    np.testing.assert_allclose(f.VRF_prediction(), total, rtol=1e-10)


def test_vrf_prediction_second_call_after_changing_gains():
    f = make_filter(g=0.8, h=0.2)
    # 1.84 / 1.76
    np.testing.assert_allclose(f.VRF_prediction(), 1.84 / 1.76, rtol=1e-10)

    f.g = 0.5
    # (0.5 + 0.4 + 0.1) / (0.5 * (4 - 1 - 0.2)) = 1.0 / 1.4
    np.testing.assert_allclose(f.VRF_prediction(), 1.0 / 1.4, rtol=1e-10)

    f.h = 0.1
    # 0.75 / 1.45
    np.testing.assert_allclose(f.VRF_prediction(), 0.75 / 1.45, rtol=1e-10)


def test_vrf_prediction_is_repeatable_and_leaves_filter_unchanged():
    f = make_filter(g=0.8, h=0.2, x=3.0, dx=2.0, dt=0.5)

    first = f.VRF_prediction()
    second = f.VRF_prediction()

    # 1.84 / 1.76 both times
    np.testing.assert_allclose([first, second], [1.84 / 1.76] * 2, rtol=1e-10)
    assert (f.x, f.dx, f.dt, f.g, f.h) == (3.0, 2.0, 0.5, 0.8, 0.2)


# LOOKS WRONG: the class docstring says x[1] and x[2] hold the first and second derivatives for "order 1 and 2 filters"; I would expect derivatives in dx only, because a g-h filter has no order 2 or order parameter, and the array example uses x for two independent variables.
# LOOKS WRONG: VRF_prediction divides by sigma^2_x without defining it; I would expect it to be named as the measurement noise variance, because the subscript x suggests the variance of the state.
# LOOKS WRONG: the array example reads `f.update(array([2,4])`; I would expect `f.update(array([2,4]))`, because a closing parenthesis is missing.
# LOOKS WRONG: the class docstring refers to "x0"; I would expect "x", because that is the constructor parameter's name.

# NOT SETTLED: VRF_prediction gives no closed form in g and h and does not state its noise assumptions; does the author mean the steady-state value under independent, equal-variance measurement noise, as tested here?
