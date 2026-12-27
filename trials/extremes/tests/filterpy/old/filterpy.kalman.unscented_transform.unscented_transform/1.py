import numpy as np
import pytest

from filterpy.kalman.unscented_transform import unscented_transform

# Sigma points are stored one per row, shape (2n+1, n), as in the documented
# mean_fn example (s = sigmas[i], weighted by Wm[i]).


def correlated_case():
    sigmas = np.array([[1., 1.], [2., 3.], [3., 2.], [0., -1.], [-1., 0.]])
    Wm = np.full(5, 0.2)
    Wc = np.full(5, 0.25)
    return sigmas, Wm, Wc


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def test_returns_mean_and_covariance_with_state_dimension():
    sigmas, Wm, Wc = correlated_case()
    result = unscented_transform(sigmas, Wm, Wc)
    assert isinstance(result, tuple)
    assert len(result) == 2
    x, P = result
    assert np.shape(x) == (2,)  # n = 2
    assert np.shape(P) == (2, 2)  # n x n


def test_one_dimension_uses_Wm_for_mean_and_Wc_for_covariance():
    sigmas = np.array([[1.], [4.], [-1.]])
    Wm = np.array([0.5, 0.3, 0.2])
    Wc = np.array([1.0, 0.2, 0.4])
    x, P = unscented_transform(sigmas, Wm, Wc)
    # x = 0.5*1 + 0.3*4 + 0.2*(-1) = 1.5
    np.testing.assert_allclose(x, [1.5])
    # residuals: -0.5, 2.5, -2.5
    # P = 1*0.25 + 0.2*6.25 + 0.4*6.25 = 4.0
    np.testing.assert_allclose(P, [[4.0]])


def test_negative_centre_weight():
    sigmas = np.array([[2.], [3.], [1.]])
    Wm = np.array([-1.0, 1.0, 1.0])
    Wc = np.array([-0.5, 1.0, 1.0])
    x, P = unscented_transform(sigmas, Wm, Wc)
    # x = -1*2 + 1*3 + 1*1 = 2
    np.testing.assert_allclose(x, [2.0])
    # P = -0.5*0 + 1*1 + 1*1 = 2
    np.testing.assert_allclose(P, [[2.0]])


def test_two_dimensions_uncorrelated():
    sigmas = np.array([[1., 2.], [3., 2.], [1., 5.], [-1., 2.], [1., -1.]])
    Wm = np.full(5, 0.2)
    Wc = np.array([0.5, 0.125, 0.25, 0.125, 0.25])
    x, P = unscented_transform(sigmas, Wm, Wc)
    # x0 = 0.2*(1+3+1-1+1) = 1;  x1 = 0.2*(2+2+5+2-1) = 2
    np.testing.assert_allclose(x, [1.0, 2.0])
    # residuals: (0,0), (2,0), (0,3), (-2,0), (0,-3)
    # P00 = 0.125*4 + 0.125*4 = 1;  P11 = 0.25*9 + 0.25*9 = 4.5;  P01 = 0
    np.testing.assert_allclose(P, [[1.0, 0.0], [0.0, 4.5]], atol=1e-12)


def test_two_dimensions_correlated():
    sigmas, Wm, Wc = correlated_case()
    x, P = unscented_transform(sigmas, Wm, Wc)
    # x0 = 0.2*(1+2+3+0-1) = 1;  x1 = 0.2*(1+3+2-1+0) = 1
    np.testing.assert_allclose(x, [1.0, 1.0])
    # residuals: (0,0), (1,2), (2,1), (-1,-2), (-2,-1)
    # P00 = 0.25*(1+4+1+4) = 2.5;  P11 = 2.5;  P01 = 0.25*(2+2+2+2) = 2
    np.testing.assert_allclose(P, [[2.5, 2.0], [2.0, 2.5]])


def test_noise_cov_is_added_to_covariance_only():
    sigmas, Wm, Wc = correlated_case()
    noise = np.array([[1.0, 0.5], [0.5, 2.0]])
    x, P = unscented_transform(sigmas, Wm, Wc, noise_cov=noise)
    # noise does not enter the mean: x = (1, 1)
    np.testing.assert_allclose(x, [1.0, 1.0])
    # [[2.5, 2], [2, 2.5]] + [[1, 0.5], [0.5, 2]] = [[3.5, 2.5], [2.5, 4.5]]
    np.testing.assert_allclose(P, [[3.5, 2.5], [2.5, 4.5]])


def test_mean_fn_receives_sigmas_and_Wm_and_sets_the_mean():
    sigmas, Wm, Wc = correlated_case()
    calls = []

    def mean_fn(points, weights):
        calls.append((np.array(points), np.array(weights)))
        return np.array([0.0, 0.0])

    x, P = unscented_transform(sigmas, Wm, Wc, mean_fn=mean_fn)
    assert calls
    np.testing.assert_allclose(calls[0][0], sigmas)
    np.testing.assert_allclose(calls[0][1], Wm)
    np.testing.assert_allclose(x, [0.0, 0.0])
    # covariance about (0,0):
    # P00 = 0.25*(1+4+9+0+1) = 3.75;  P11 = 0.25*(1+9+4+1+0) = 3.75
    # P01 = 0.25*(1+6+6+0+0) = 3.25
    np.testing.assert_allclose(P, [[3.75, 3.25], [3.25, 3.75]])


def test_residual_fn_is_used_for_covariance():
    sigmas, Wm, Wc = correlated_case()

    def residual_fn(a, b):
        return 2.0 * (a - b)

    x, P = unscented_transform(sigmas, Wm, Wc, residual_fn=residual_fn)
    np.testing.assert_allclose(x, [1.0, 1.0])
    # residuals doubled, so covariance is 4 * [[2.5, 2], [2, 2.5]]
    np.testing.assert_allclose(P, [[10.0, 8.0], [8.0, 10.0]])


def test_angle_state_across_wraparound():
    d = 0.1
    sigmas = np.array([[np.pi], [-np.pi + d], [np.pi - d]])
    Wm = np.array([0.0, 0.5, 0.5])
    Wc = np.array([0.0, 0.5, 0.5])

    def mean_fn(points, weights):
        return np.array([np.arctan2(np.dot(weights, np.sin(points[:, 0])),
                                    np.dot(weights, np.cos(points[:, 0])))])

    def residual_fn(a, b):
        return wrap(a - b)

    x, P = unscented_transform(sigmas, Wm, Wc,
                               mean_fn=mean_fn, residual_fn=residual_fn)
    # the two weighted angles are symmetric about pi
    assert wrap(x[0] - np.pi) == pytest.approx(0.0, abs=1e-12)
    # P = 0.5*d^2 + 0.5*d^2 = 0.01
    np.testing.assert_allclose(P, [[0.01]])


# LOOKS WRONG: sigmas is documented as size (n, 2n+1), I would expect (2n+1, n), because the mean_fn example treats each row sigmas[i] as one point weighted by Wm[i].
# LOOKS WRONG: the residual_fn example returns the scalar a[0] - b[0], I would expect a vector of every state component, because x and y are stated to be state vectors.
# LOOKS WRONG: "359-1 degrees is 2, not 358" is stated, I would expect 359 - 1 to wrap to -2 (or 1 - 359 to 2), because the sign is reversed and the example code gives -2.
# LOOKS WRONG: Wm and Wc are sized "# sigmas per dimension", I would expect one weight per sigma point (length 2n+1), because the mean_fn example indexes Wm once per point.
