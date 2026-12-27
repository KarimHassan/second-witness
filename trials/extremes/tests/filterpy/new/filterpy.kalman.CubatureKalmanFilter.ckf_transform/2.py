import numpy as np
import pytest

from filterpy.kalman.CubatureKalmanFilter import ckf_transform


# Each row is one cubature point: 4 points (2n) in n = 2 dimensions.
POINTS = np.array([[1.0, 2.0],
                   [3.0, 2.0],
                   [5.0, 6.0],
                   [7.0, 6.0]])
Q = np.array([[0.5, 0.1],
              [0.1, 0.25]])

# mean = ((1+3+5+7)/4, (2+2+6+6)/4) = (4, 4)
MEAN = np.array([4.0, 4.0])
# deviations: (-3,-2), (-1,-2), (1,2), (3,2), each with weight 1/4
# Pxx = (9+1+1+9)/4 = 5
# Pyy = (4+4+4+4)/4 = 4
# Pxy = (6+2+2+6)/4 = 4
SPREAD = np.array([[5.0, 4.0],
                   [4.0, 4.0]])
# add noise covariance: [[5+0.5, 4+0.1], [4+0.1, 4+0.25]]
COV = np.array([[5.5, 4.1],
                [4.1, 4.25]])


def check(result, expected_mean, expected_cov):
    mean, cov = result
    # The documentation does not fix whether the mean is (n,) or (n, 1).
    assert np.size(mean) == np.size(expected_mean)
    assert np.shape(cov) == np.shape(expected_cov)
    np.testing.assert_allclose(np.ravel(mean), expected_mean, rtol=1e-6)
    np.testing.assert_allclose(cov, expected_cov, rtol=1e-6)


def test_mean_and_covariance_with_noise():
    check(ckf_transform(POINTS.copy(), Q.copy()), MEAN, COV)


def test_zero_noise_gives_spread_of_points():
    check(ckf_transform(POINTS.copy(), np.zeros((2, 2))), MEAN, SPREAD)


def test_one_dimension():
    # mean = (1+3)/2 = 2
    # cov = ((1-2)^2 + (3-2)^2)/2 + 0.5 = 1 + 0.5 = 1.5
    result = ckf_transform(np.array([[1.0], [3.0]]), np.array([[0.5]]))
    check(result, np.array([2.0]), np.array([[1.5]]))


def test_three_dimensions():
    # points are mean +/- offsets along each axis, 6 points (2n, n = 3)
    center = np.array([1.0, -2.0, 3.0])
    offsets = np.diag([1.0, 2.0, 3.0])
    Xs = np.vstack([center + offsets, center - offsets])
    # variance on axis i = 2 * offset_i^2 / 6 = (1/3, 4/3, 3)
    # plus Q = identity: (4/3, 7/3, 4); off-diagonals are 0
    mean, cov = ckf_transform(Xs, np.eye(3))
    np.testing.assert_allclose(np.ravel(mean), center, rtol=1e-12)
    np.testing.assert_allclose(cov, np.diag([4/3, 7/3, 4.0]),
                               rtol=1e-12, atol=1e-12)


def test_recovers_moments_of_spherical_radial_points():
    # x = (1, 2), P = diag(4, 9), points x +/- sqrt(n) * sqrt(P) columns
    a = np.sqrt(2.0) * 2.0
    b = np.sqrt(2.0) * 3.0
    Xs = np.array([[1 + a, 2.0],
                   [1.0, 2 + b],
                   [1 - a, 2.0],
                   [1.0, 2 - b]])
    # Pxx = 2*a^2/4 = 4, Pyy = 2*b^2/4 = 9, Pxy = 0
    mean, cov = ckf_transform(Xs, np.zeros((2, 2)))
    np.testing.assert_allclose(np.ravel(mean), [1.0, 2.0], rtol=1e-12)
    np.testing.assert_allclose(cov, [[4.0, 0.0], [0.0, 9.0]],
                               rtol=1e-12, atol=1e-12)


def test_shifted_points_shift_mean_only():
    # mean = (4 + 1000, 4 - 1000) = (1004, -996); covariance is unchanged
    shift = np.array([1000.0, -1000.0])
    result = ckf_transform(POINTS + shift, Q.copy())
    check(result, np.array([1004.0, -996.0]), COV)


def test_very_small_numbers():
    # units scaled by s = 1e-12: mean scales by s, covariances by s^2
    # mean = (4e-12, 4e-12); cov = COV * 1e-24
    s = 1e-12
    result = ckf_transform(POINTS * s, Q * s**2)
    check(result, MEAN * 1e-12, COV * 1e-24)


def test_very_large_numbers():
    # units scaled by s = 1e12: mean = (4e12, 4e12); cov = COV * 1e24
    s = 1e12
    result = ckf_transform(POINTS * s, Q * s**2)
    check(result, MEAN * 1e12, COV * 1e24)


def test_second_call_with_changed_noise():
    Xs = POINTS.copy()
    noise = Q.copy()
    check(ckf_transform(Xs, noise), MEAN, COV)
    noise *= 2.0
    # cov = SPREAD + 2Q = [[5+1, 4+0.2], [4+0.2, 4+0.5]]
    check(ckf_transform(Xs, noise), MEAN,
          np.array([[6.0, 4.2], [4.2, 4.5]]))


def test_second_call_with_changed_points():
    Xs = POINTS.copy()
    noise = Q.copy()
    check(ckf_transform(Xs, noise), MEAN, COV)
    Xs *= 2.0
    # mean = 2 * (4, 4) = (8, 8)
    # cov = 4*SPREAD + Q = [[20.5, 16.1], [16.1, 16.25]]
    check(ckf_transform(Xs, noise), np.array([8.0, 8.0]),
          np.array([[20.5, 16.1], [16.1, 16.25]]))


# LOOKS WRONG: the return is described as the "covariance matrix of the cubature points", I would expect "covariance of the points plus Q", because the cubature Kalman filter adds the noise covariance and Q is otherwise unused.
# LOOKS WRONG: the second return value is named "variance", I would expect "covariance", because it is described as a covariance matrix.

# NOT SETTLED: array layout, is Xs (number of points, dimension) with one point per row, as these tests assume?
# NOT SETTLED: mean shape, should the mean be returned as (n,) or as a column (n, 1)?
