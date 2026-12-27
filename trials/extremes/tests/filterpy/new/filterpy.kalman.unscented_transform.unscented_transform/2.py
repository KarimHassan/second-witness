import numpy as np
import pytest

from filterpy.kalman.unscented_transform import unscented_transform

# Each ROW of sigmas is one sigma point, as in the documented mean_fn example
# (sigmas[i] is weighted by Wm[i]). Here n = 2, so there are 5 points.
SIGMAS = np.array([[1.0, 2.0],
                   [3.0, 3.0],
                   [2.0, 5.0],
                   [-1.0, 1.0],
                   [0.0, -1.0]])
W = np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6])

# x0 = 1/3*1 + (3 + 2 - 1 + 0)/6 = 1/3 + 4/6 = 1
# x1 = 1/3*2 + (3 + 5 + 1 - 1)/6 = 2/3 + 8/6 = 2
MEAN = np.array([1.0, 2.0])

# deviations: [0,0], [2,1], [1,3], [-2,-1], [-1,-3]
# P00 = (4 + 1 + 4 + 1)/6 = 5/3
# P01 = (2 + 3 + 2 + 3)/6 = 5/3
# P11 = (1 + 9 + 1 + 9)/6 = 10/3
COV = np.array([[5 / 3, 5 / 3],
                [5 / 3, 10 / 3]])

NOISE = np.array([[1.0, 0.5],
                  [0.5, 2.0]])


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_mean_and_covariance():
    x, P = unscented_transform(SIGMAS, W, W)
    assert x.shape == (2,)
    assert P.shape == (2, 2)
    close(x, MEAN)
    close(P, COV)


def test_noise_cov_is_added():
    x, P = unscented_transform(SIGMAS, W, W, noise_cov=NOISE)
    close(x, MEAN)
    # [[5/3 + 1, 5/3 + 0.5], [5/3 + 0.5, 10/3 + 2]]
    close(P, [[8 / 3, 13 / 6], [13 / 6, 16 / 3]])


def test_mean_uses_Wm_and_covariance_uses_Wc():
    sigmas = np.array([[1.0], [3.0], [7.0]])
    Wm = np.array([0.5, 0.25, 0.25])
    Wc = np.array([1.5, 0.25, 0.25])
    x, P = unscented_transform(sigmas, Wm, Wc, noise_cov=np.array([[0.5]]))
    # x = 0.5*1 + 0.25*3 + 0.25*7 = 3
    close(x, [3.0])
    # P = 1.5*(-2)^2 + 0.25*0^2 + 0.25*4^2 + 0.5 = 6 + 0 + 4 + 0.5 = 10.5
    close(P, [[10.5]])


def test_negative_center_weight():
    sigmas = np.array([[2.0], [3.0], [4.0]])
    Wm = np.array([-1.0, 1.0, 1.0])
    Wc = np.array([1.0, 1.0, 1.0])
    x, P = unscented_transform(sigmas, Wm, Wc)
    # x = -2 + 3 + 4 = 5
    close(x, [5.0])
    # P = (-3)^2 + (-2)^2 + (-1)^2 = 14
    close(P, [[14.0]])


def test_mean_fn_is_used_with_Wm():
    Wm = W.copy()
    Wc = 2 * W

    def mean_fn(sigmas, weights):
        np.testing.assert_allclose(sigmas, SIGMAS)
        np.testing.assert_allclose(weights, Wm)
        return np.array([0.0, 0.0])

    x, P = unscented_transform(SIGMAS, Wm, Wc, mean_fn=mean_fn)
    close(x, [0.0, 0.0] if False else np.zeros(2))
    # sum W s s^T = COV + MEAN MEAN^T = [[8/3, 11/3], [11/3, 22/3]]
    # Wc = 2W doubles it
    close(P, [[16 / 3, 22 / 3], [22 / 3, 44 / 3]])


def test_residual_fn_is_used_for_covariance():
    def residual_fn(a, b):
        return (a - b) * np.array([2.0, 3.0])

    _, P = unscented_transform(SIGMAS, W, W, residual_fn=residual_fn)
    # P_ij = COV_ij * k_i * k_j with k = [2, 3]
    # [[5/3*4, 5/3*6], [5/3*6, 10/3*9]]
    close(P, [[20 / 3, 10.0], [10.0, 30.0]])


def test_angles_with_mean_fn_and_residual_fn():
    sigmas = np.array([[0.05], [0.15], [2 * np.pi - 0.05]])
    W1 = np.array([0.5, 0.25, 0.25])

    def mean_fn(s, w):
        return np.array([np.arctan2(np.dot(w, np.sin(s[:, 0])),
                                    np.dot(w, np.cos(s[:, 0])))])

    def residual_fn(a, b):
        return (a - b + np.pi) % (2 * np.pi) - np.pi

    x, P = unscented_transform(sigmas, W1, W1, mean_fn=mean_fn,
                               residual_fn=residual_fn)
    # points are 0.05 and 0.05 +/- 0.1, symmetric, so the mean is 0.05
    close(x, [0.05])
    # P = 0.25*0.1^2 + 0.25*0.1^2 = 0.005
    close(P, [[0.005]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_values(scale):
    x, P = unscented_transform(SIGMAS * scale, W, W,
                               noise_cov=NOISE * scale**2)
    # mean scales by s: [1, 2]*s
    np.testing.assert_allclose(x, MEAN * scale, rtol=1e-6)
    # covariance and noise scale by s^2: [[8/3, 13/6], [13/6, 16/3]]*s^2
    expected = np.array([[8 / 3, 13 / 6], [13 / 6, 16 / 3]]) * scale**2
    np.testing.assert_allclose(P, expected, rtol=1e-6)


def test_second_call_after_changing_sigmas_in_place():
    sigmas = SIGMAS.copy()
    unscented_transform(sigmas, W, W)
    sigmas *= 2
    x, P = unscented_transform(sigmas, W, W)
    # mean doubles: [2, 4]; covariance quadruples
    close(x, [2.0, 4.0])
    close(P, [[20 / 3, 20 / 3], [20 / 3, 40 / 3]])


def test_second_call_after_changing_noise_and_weights():
    noise = NOISE.copy()
    unscented_transform(SIGMAS, W, W, noise_cov=noise)
    noise *= 10
    x, P = unscented_transform(SIGMAS, W, 3 * W, noise_cov=noise)
    close(x, MEAN)
    # 3*COV + 10*NOISE = [[5 + 10, 5 + 5], [5 + 5, 10 + 20]]
    close(P, [[15.0, 10.0], [10.0, 30.0]])


def test_second_call_without_noise_does_not_keep_it():
    unscented_transform(SIGMAS, W, W, noise_cov=NOISE)
    x, P = unscented_transform(SIGMAS, W, W)
    close(x, MEAN)
    close(P, COV)


# LOOKS WRONG: sigmas is "of size (n, 2n+1)", I would expect (2n+1, n), because the mean_fn example takes sigmas[i] as one state vector weighted by Wm[i].
# LOOKS WRONG: "359-1 degreees is 2, not 358", I would expect 359 - 1 to wrap to -2, because 359 degrees is -1 degree and -1 - 1 = -2.
# LOOKS WRONG: the residual_fn example returns only the scalar wrapped a[0]-b[0], I would expect a residual vector of the state's size, because x and y are stated to be state vectors and the covariance needs every component.
