import numpy as np
import pytest

from filterpy.kalman import JulierSigmaPoints, MerweScaledSigmaPoints
from filterpy.kalman.UKF import UnscentedKalmanFilter


def make_filter(dim_x, dim_z, points, **kwargs):
    return UnscentedKalmanFilter(
        dim_x=dim_x, dim_z=dim_z, dt=1.0,
        hx=lambda x: np.zeros(dim_z), fx=lambda x, dt: x,
        points=points, **kwargs)


def wrap_residual(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


# n=2, alpha=1, beta=2, kappa=1: lambda = 1^2*(2+1) - 2 = 1
# Wm0 = 1/(2+1) = 1/3
# Wc0 = 1/3 + (1 - 1^2 + 2) = 7/3
# Wc1..4 = 1/(2*(2+1)) = 1/6
X = np.array([1.0, 2.0])
Z = np.array([10.0, 20.0, 30.0])
DX = np.array([[1, 0], [2, 1], [0, 3], [-1, 0], [0, -2]], dtype=float)
DZ = np.array([[3, 0, 1], [1, 2, 0], [0, 1, -1], [2, 0, 0], [0, 1, 4]],
              dtype=float)


def test_weighted_sum_of_outer_products_uses_covariance_weights():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = make_filter(2, 3, points)

    result = kf.cross_variance(X, Z, X + DX, Z + DZ)

    # i=0: 7/3 * [[3,0,1],[0,0,0]] = [[7,0,7/3],[0,0,0]]
    # i=1: [[2,4,0],[1,2,0]]
    # i=2: [[0,0,0],[0,3,-3]]
    # i=3: [[-2,0,0],[0,0,0]]
    # i=4: [[0,0,0],[0,-2,-8]]
    # (i=1..4 summed)/6 = [[0,4,0],[1,3,-11]]/6
    expected = np.array([[7.0, 2 / 3, 7 / 3],
                         [1 / 6, 1 / 2, -11 / 6]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_result_shape_is_dim_x_by_dim_z():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = make_filter(2, 3, points)

    result = kf.cross_variance(X, Z, X + DX, Z + DZ)

    # state has 2 elements, measurement has 3
    assert result.shape == (2, 3)


def test_julier_points_weights():
    points = JulierSigmaPoints(2, kappa=2.0)
    kf = make_filter(2, 3, points)

    result = kf.cross_variance(X, Z, X + DX, Z + DZ)

    # W0 = kappa/(n+kappa) = 2/4 = 1/2; others = 1/(2*4) = 1/8
    # i=0: 1/2 * [[3,0,1],[0,0,0]] = [[3/2,0,1/2],[0,0,0]]
    # others: [[0,4,0],[1,3,-11]]/8 = [[0,1/2,0],[1/8,3/8,-11/8]]
    expected = np.array([[1.5, 0.5, 0.5],
                         [0.125, 0.375, -1.375]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_linear_measurement_gives_P_H_transpose():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = make_filter(2, 3, points)
    x = np.array([5.0, -3.0])
    P = np.array([[4.0, 1.0], [1.0, 2.0]])
    H = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    sigmas_f = points.sigma_points(x, P)
    sigmas_h = sigmas_f @ H.T

    result = kf.cross_variance(x, H @ x, sigmas_f, sigmas_h)

    # H^T = [[1,1,0],[0,1,2]]
    # row 0: [4,1] H^T = [4, 4+1, 2] = [4,5,2]
    # row 1: [1,2] H^T = [1, 1+2, 4] = [1,3,4]
    expected = np.array([[4.0, 5.0, 2.0],
                         [1.0, 3.0, 4.0]])
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_custom_residual_functions_are_used_for_angles():
    # n=1, alpha=1, beta=0, kappa=2: lambda = 2
    # Wc0 = 2/3 + 0 = 2/3; Wc1 = Wc2 = 1/(2*3) = 1/6
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=0.0, kappa=2.0)
    kf = make_filter(1, 1, points,
                     residual_x=wrap_residual, residual_z=wrap_residual)
    x = np.array([np.pi - 0.1])
    z = np.array([-np.pi + 0.1])
    # wrapped state deviations: 0, +0.2, -0.2
    sigmas_f = np.array([[np.pi - 0.1], [-np.pi + 0.1], [np.pi - 0.3]])
    # wrapped measurement deviations: 0, +0.3, -0.3
    sigmas_h = np.array([[-np.pi + 0.1], [-np.pi + 0.4], [np.pi - 0.2]])

    result = kf.cross_variance(x, z, sigmas_f, sigmas_h)

    # 1/6*(0.2*0.3) + 1/6*(-0.2*-0.3) = 0.12/6 = 0.02
    np.testing.assert_allclose(result, np.array([[0.02]]), atol=1e-12)


def test_sigma_points_equal_to_means_give_zero():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    kf = make_filter(2, 3, points)

    result = kf.cross_variance(X, Z, np.tile(X, (5, 1)), np.tile(Z, (5, 1)))

    # every deviation is 0, so every outer product is 0
    np.testing.assert_allclose(result, np.zeros((2, 3)), atol=1e-12)


# LOOKS WRONG: "state_add ... Function that subtracts two state vectors", expected "adds", since the same entry says default np.add and it computes x + K@y.
# LOOKS WRONG: "359-1 degreees is 2, not 358", expected -2, since 359 - 1 = 358 wraps to -2 under the x - y convention.
# LOOKS WRONG: the residual example returns the scalar a[0] - b[0], expected a vector residual, since the text says x and y are state vectors, not scalars.
