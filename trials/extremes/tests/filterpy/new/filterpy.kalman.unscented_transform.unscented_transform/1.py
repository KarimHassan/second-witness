import numpy as np
import pytest

from filterpy.kalman.unscented_transform import unscented_transform

# Each row of `sigmas` is one sigma point, as in the documented state_mean
# example (sigmas[i] is a state vector weighted by Wm[i]).
SIGMAS = np.array([[1.0, 2.0],
                   [5.0, 4.0],
                   [3.0, 6.0],
                   [-1.0, 0.0],
                   [1.0, -2.0]])
WM = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
WC = np.array([1.5, 0.125, 0.125, 0.125, 0.125])
NOISE = np.array([[0.5, 0.1],
                  [0.1, 0.25]])

# mean[0] = 0.5*1 + 0.125*(5 + 3 - 1 + 1) = 1.5
# mean[1] = 0.5*2 + 0.125*(4 + 6 + 0 - 2) = 2.0
MEAN = np.array([1.5, 2.0])

# deviations: (-0.5,0), (3.5,2), (1.5,4), (-2.5,-2), (-0.5,-4)
# P00 = 1.5*0.25 + 0.125*(12.25 + 2.25 + 6.25 + 0.25) = 3.0
# P01 = 1.5*0 + 0.125*(7 + 6 + 5 + 2) = 2.5
# P11 = 1.5*0 + 0.125*(4 + 16 + 4 + 16) = 5.0
COV = np.array([[3.0, 2.5],
                [2.5, 5.0]])


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_mean_and_covariance_without_noise():
    x, P = unscented_transform(SIGMAS, WM, WC)
    check(x, MEAN)
    check(P, COV)


def test_noise_cov_is_added():
    x, P = unscented_transform(SIGMAS, WM, WC, noise_cov=NOISE)
    check(x, MEAN)
    # COV + NOISE = [[3+0.5, 2.5+0.1], [2.5+0.1, 5+0.25]]
    check(P, np.array([[3.5, 2.6], [2.6, 5.25]]))


def test_one_dimensional_state():
    sigmas = np.array([[10.0], [13.0], [7.0]])
    w = np.array([0.5, 0.25, 0.25])
    x, P = unscented_transform(sigmas, w, w)
    # mean = 0.5*10 + 0.25*13 + 0.25*7 = 10
    check(x, np.array([10.0]))
    # P = 0.25*9 + 0.25*9 = 4.5
    check(P, np.array([[4.5]]))


def test_custom_mean_fn_is_used_for_mean_and_covariance():
    def mean_fn(sigmas, Wm):
        return np.array([1.0, 2.0])

    x, P = unscented_transform(SIGMAS, WM, WC, mean_fn=mean_fn)
    check(x, np.array([1.0, 2.0]))
    # deviations: (0,0), (4,2), (2,4), (-2,-2), (0,-4)
    # P00 = 0.125*(16 + 4 + 4 + 0) = 3.0
    # P01 = 0.125*(8 + 8 + 4 + 0) = 2.5
    # P11 = 0.125*(4 + 16 + 4 + 16) = 5.0
    np.testing.assert_allclose(P, np.array([[3.0, 2.5], [2.5, 5.0]]), rtol=1e-6)


def test_custom_residual_fn_is_used_for_covariance():
    def residual_fn(a, b):
        return 2.0 * (a - b)

    x, P = unscented_transform(SIGMAS, WM, WC, residual_fn=residual_fn)
    check(x, MEAN)
    # every residual is doubled, so P = 4*COV = [[12, 10], [10, 20]]
    check(P, np.array([[12.0, 10.0], [10.0, 20.0]]))


def test_angles_wrapping_around_pi():
    def wrap(a):
        return (a + np.pi) % (2 * np.pi) - np.pi

    def mean_fn(sigmas, Wm):
        s = np.dot(Wm, np.sin(sigmas[:, 0]))
        c = np.dot(Wm, np.cos(sigmas[:, 0]))
        return np.array([np.arctan2(s, c)])

    def residual_fn(a, b):
        return wrap(a - b)

    sigmas = np.array([[np.pi], [-np.pi + 0.2], [np.pi - 0.2]])
    w = np.array([0.5, 0.25, 0.25])
    x, P = unscented_transform(sigmas, w, w, mean_fn=mean_fn,
                               residual_fn=residual_fn)
    # symmetric about pi, so the mean is pi (equivalently -pi)
    assert abs(wrap(x[0] - np.pi)) < 1e-9
    # residuals 0, +0.2, -0.2: P = 0.25*0.04 + 0.25*0.04 = 0.02
    check(P, np.array([[0.02]]))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_values(scale):
    x, P = unscented_transform(SIGMAS * scale, WM, WC,
                               noise_cov=NOISE * scale**2)
    # mean scales by s: (1.5s, 2s)
    check(x, MEAN * scale)
    # covariance scales by s^2: [[3.5, 2.6], [2.6, 5.25]] * s^2
    check(P, np.array([[3.5, 2.6], [2.6, 5.25]]) * scale**2)


def test_second_call_with_changed_noise():
    unscented_transform(SIGMAS, WM, WC, noise_cov=NOISE)
    x, P = unscented_transform(SIGMAS, WM, WC, noise_cov=2 * NOISE)
    check(x, MEAN)
    # COV + 2*NOISE = [[3+1, 2.5+0.2], [2.5+0.2, 5+0.5]]
    check(P, np.array([[4.0, 2.7], [2.7, 5.5]]))


def test_second_call_after_modifying_sigmas_in_place():
    sigmas = SIGMAS.copy()
    unscented_transform(sigmas, WM, WC)
    sigmas *= 3.0
    x, P = unscented_transform(sigmas, WM, WC)
    # mean = 3*(1.5, 2) = (4.5, 6)
    check(x, np.array([4.5, 6.0]))
    # P = 9*COV = [[27, 22.5], [22.5, 45]]
    check(P, np.array([[27.0, 22.5], [22.5, 45.0]]))


def test_second_call_with_changed_covariance_weights():
    unscented_transform(SIGMAS, WM, WC)
    x, P = unscented_transform(SIGMAS, WM, 2 * WC)
    check(x, MEAN)
    # P = 2*COV = [[6, 5], [5, 10]]
    check(P, np.array([[6.0, 5.0], [5.0, 10.0]]))


# LOOKS WRONG: sigmas has size (n, 2n+1), I would expect (2n+1, n), because the state_mean example treats each row sigmas[i] as one state vector weighted by Wm[i].
# LOOKS WRONG: the residual example returns the scalar wrapped a[0] - b[0], I would expect a vector with one residual per state component, because x and y are said to be state vectors and P needs every component.
# LOOKS WRONG: "359-1 degrees is 2, not 358", I would expect 359-1 to wrap to -2 (or 1-359 to 2), because 359 degrees lies 2 degrees below 1 degree.
# LOOKS WRONG: Wm and Wc have size "[# sigmas per dimension]", I would expect one weight per sigma point (2n+1), because each point is weighted once across all dimensions.
