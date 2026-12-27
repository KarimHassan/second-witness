import numpy as np
import pytest

from filterpy.kalman.unscented_transform import unscented_transform

# Sigma points are stored one per row, shape (2n+1, n), as the mean_fn example
# indexes them (s = sigmas[i], weighted by Wm[i]).
SIGMAS = np.array([[0.0, 0.0],
                   [4.0, 2.0],
                   [0.0, 4.0],
                   [0.0, 0.0],
                   [0.0, 2.0]])
WM = np.array([0.0, 0.25, 0.25, 0.25, 0.25])
WC = np.array([2.0, 0.5, 0.5, 0.5, 0.5])

# mean = 0.25 * ([4,2] + [0,4] + [0,0] + [0,2]) = [1, 2]
MEAN = np.array([1.0, 2.0])

# deviations: [-1,-2], [3,0], [-1,2], [-1,-2], [-1,0]
# P00 = 2*1 + 0.5*(9+1+1+1) = 8
# P11 = 2*4 + 0.5*(0+4+4+0) = 12
# P01 = 2*2 + 0.5*(0-2+2+0) = 4
COV = np.array([[8.0, 4.0],
                [4.0, 12.0]])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def test_returns_mean_and_covariance_with_expected_shapes():
    result = unscented_transform(SIGMAS, WM, WC)

    assert isinstance(result, tuple)
    assert len(result) == 2
    x, P = result
    assert x.shape == (2,)
    assert P.shape == (2, 2)


def test_mean_uses_Wm_and_covariance_uses_Wc():
    x, P = unscented_transform(SIGMAS, WM, WC)

    np.testing.assert_allclose(x, MEAN)  # [1, 2], derived above
    np.testing.assert_allclose(P, COV)  # [[8,4],[4,12]], derived above


def test_noise_cov_is_added_to_covariance_only():
    Q = np.array([[1.0, 0.5],
                  [0.5, 2.0]])

    x, P = unscented_transform(SIGMAS, WM, WC, noise_cov=Q)

    np.testing.assert_allclose(x, MEAN)  # noise does not move the mean
    # [[8+1, 4+0.5], [4+0.5, 12+2]]
    np.testing.assert_allclose(P, [[9.0, 4.5], [4.5, 14.0]])


def test_one_dimensional_state_with_negative_center_weight():
    sigmas = np.array([[1.0], [4.0], [2.0]])
    Wm = np.array([-1.0, 1.0, 1.0])
    Wc = np.array([-0.5, 1.0, 1.0])

    x, P = unscented_transform(sigmas, Wm, Wc)

    np.testing.assert_allclose(x, [5.0])  # -1 + 4 + 2 = 5
    # deviations -4, -1, -3: -0.5*16 + 1 + 9 = 2
    np.testing.assert_allclose(P, [[2.0]])


def test_mean_fn_receives_sigmas_and_Wm_and_its_result_is_the_mean():
    calls = []

    def mean_fn(sigmas, weights):
        calls.append((np.array(sigmas), np.array(weights)))
        return np.array([3.0, 1.0])

    x, P = unscented_transform(SIGMAS, WM, WC, mean_fn=mean_fn)

    assert len(calls) >= 1
    np.testing.assert_allclose(calls[0][0], SIGMAS)
    np.testing.assert_allclose(calls[0][1], WM)
    np.testing.assert_allclose(x, [3.0, 1.0])  # value returned by mean_fn
    # deviations from [3,1]: [-3,-1], [1,1], [-3,3], [-3,-1], [-3,1]
    # P00 = 2*9 + 0.5*(1+9+9+9) = 32
    # P11 = 2*1 + 0.5*(1+9+1+1) = 8
    # P01 = 2*3 + 0.5*(1-9+3-3) = 2
    np.testing.assert_allclose(P, [[32.0, 2.0], [2.0, 8.0]])


def test_residual_fn_is_used_for_covariance():
    def residual(a, b):
        return 2.0 * (a - b)

    x, P = unscented_transform(SIGMAS, WM, WC, residual_fn=residual)

    np.testing.assert_allclose(x, MEAN)  # [1, 2]
    # each residual doubles, so outer products are 4x: 4*[[8,4],[4,12]]
    np.testing.assert_allclose(P, [[32.0, 16.0], [16.0, 48.0]])


def test_noise_cov_is_not_passed_through_residual_fn_scaling():
    def residual(a, b):
        return 2.0 * (a - b)

    x, P = unscented_transform(SIGMAS, WM, WC, noise_cov=np.eye(2),
                               residual_fn=residual)

    # 4*[[8,4],[4,12]] + I = [[33,16],[16,49]]
    np.testing.assert_allclose(P, [[33.0, 16.0], [16.0, 49.0]])


def test_angle_state_with_mean_fn_and_residual_fn():
    # angles pi, pi-0.2, pi+0.2 (the last written as -pi+0.2)
    sigmas = np.array([[np.pi], [np.pi - 0.2], [-np.pi + 0.2]])
    weights = np.array([0.5, 0.25, 0.25])

    def mean_fn(points, w):
        return np.array([np.arctan2(np.dot(w, np.sin(points[:, 0])),
                                    np.dot(w, np.cos(points[:, 0])))])

    def residual(a, b):
        return wrap(a - b)

    x, P = unscented_transform(sigmas, weights, weights,
                               mean_fn=mean_fn, residual_fn=residual)

    # symmetric about pi, so the circular mean is pi (equivalently -pi)
    assert wrap(x[0] - np.pi) == pytest.approx(0.0, abs=1e-12)
    # residuals 0, -0.2, +0.2: 0.25*0.04 + 0.25*0.04 = 0.02
    np.testing.assert_allclose(P, [[0.02]])


# LOOKS WRONG: sigmas is documented as size (n, 2n+1), expected (2n+1, n), because the mean_fn example treats sigmas[i] as one state vector weighted by Wm[i].
# LOOKS WRONG: the residual_fn example returns only the scalar a[0] - b[0], expected a full state-vector residual with the angle component wrapped, because x and y are state vectors and the covariance needs every dimension.
# LOOKS WRONG: "359-1 degrees is 2, not 358" is stated, expected -2 for 359 - 1 (or 2 for 1 - 359), because the wrapped difference has the opposite sign.
# LOOKS WRONG: Wm and Wc are sized "[# sigmas per dimension]", expected length 2n+1 (one weight per sigma point), because the example indexes Wm[i] over all sigma points.
