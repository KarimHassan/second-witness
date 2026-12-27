import numpy as np
import pytest

from filterpy.kalman.CubatureKalmanFilter import ckf_transform


# These tests take each row of Xs to be one cubature point, with equal weights 1/m
# (the third-degree cubature rule), and Q to be additive noise.


def check(Xs, Q, expected_mean, expected_cov):
    mean, cov = ckf_transform(Xs, Q)
    n = Xs.shape[1]

    assert np.size(mean) == n
    assert np.shape(cov) == (n, n)
    np.testing.assert_allclose(np.ravel(mean), expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov, expected_cov, rtol=1e-12, atol=1e-12)


def test_one_dimension_without_noise():
    Xs = np.array([[1.0], [3.0]])
    Q = np.array([[0.0]])
    # mean = (1 + 3) / 2 = 2
    # cov = ((-1)^2 + 1^2) / 2 = 1
    check(Xs, Q, [2.0], [[1.0]])


def test_one_dimension_adds_noise():
    Xs = np.array([[1.0], [3.0]])
    Q = np.array([[0.5]])
    # mean = (1 + 3) / 2 = 2
    # cov = ((-1)^2 + 1^2) / 2 + 0.5 = 1.5
    check(Xs, Q, [2.0], [[1.5]])


def test_two_dimensions_uncorrelated_points():
    Xs = np.array([[3.0, 2.0], [1.0, 5.0], [-1.0, 2.0], [1.0, -1.0]])
    Q = np.zeros((2, 2))
    # mean = ((3+1-1+1)/4, (2+5+2-1)/4) = (1, 2)
    # deviations = (2,0), (0,3), (-2,0), (0,-3)
    # cov_xx = (4+4)/4 = 2, cov_yy = (9+9)/4 = 4.5, cov_xy = 0
    check(Xs, Q, [1.0, 2.0], [[2.0, 0.0], [0.0, 4.5]])


def test_two_dimensions_correlated_points_with_full_noise():
    Xs = np.array([[2.0, 3.0], [4.0, 7.0], [6.0, 5.0], [8.0, 9.0]])
    Q = np.array([[1.0, 0.5], [0.5, 2.0]])
    # mean = (20/4, 24/4) = (5, 6)
    # deviations = (-3,-3), (-1,1), (1,-1), (3,3)
    # cov_xx = (9+1+1+9)/4 = 5, cov_yy = 5, cov_xy = (9-1-1+9)/4 = 4
    # cov + Q = [[5+1, 4+0.5], [4+0.5, 5+2]] = [[6, 4.5], [4.5, 7]]
    check(Xs, Q, [5.0, 6.0], [[6.0, 4.5], [4.5, 7.0]])


def test_recovers_moments_used_to_generate_cubature_points():
    x = np.array([1.0, -2.0])
    S = np.array([[2.0, 0.0], [1.0, 3.0]])
    # points are x +/- sqrt(n) * column i of S, with n = 2
    offsets = np.sqrt(2.0) * S.T
    Xs = np.vstack((x + offsets, x - offsets))
    Q = np.diag([0.25, 0.75])
    # mean = x = (1, -2), since the offsets cancel
    # S S^T = [[4, 2], [2, 1+9]] = [[4, 2], [2, 10]]
    # S S^T + Q = [[4.25, 2], [2, 10.75]]
    check(Xs, Q, [1.0, -2.0], [[4.25, 2.0], [2.0, 10.75]])


def test_identical_points_leave_only_noise():
    Xs = np.tile([4.0, -1.0, 2.0], (6, 1))
    Q = np.diag([1.0, 2.0, 3.0])
    # mean = the repeated point = (4, -1, 2)
    # all deviations are zero, so cov = 0 + Q = Q
    check(Xs, Q, [4.0, -1.0, 2.0], [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])


def test_point_order_does_not_matter():
    Xs = np.array([[8.0, 9.0], [4.0, 7.0], [2.0, 3.0], [6.0, 5.0]])
    Q = np.zeros((2, 2))
    # same points as the correlated case, reordered:
    # mean = (5, 6), cov = [[5, 4], [4, 5]]
    check(Xs, Q, [5.0, 6.0], [[5.0, 4.0], [4.0, 5.0]])


# LOOKS WRONG: the return value is described as the "covariance matrix of the cubature points", but I expect that covariance plus Q, because the cubature Kalman filter adds the noise covariance to the spread of the propagated points.

# NOT SETTLED: the layout of Xs is not stated (these tests use one point per row), so should it be (num_points, dim) or (dim, num_points)?
# NOT SETTLED: the shape of the returned mean is not stated (these tests accept either), so should it be (dim,) or (dim, 1)?
