import numpy as np
from numpy.testing import assert_allclose

from filterpy.kalman.CubatureKalmanFilter import ckf_transform

# Convention assumed throughout: each row of Xs is one cubature point.
# Cubature points are equally weighted (1/m for m points), and the additive
# noise covariance Q is added to the spread of the points.


def base_points():
    return np.array([[1.0, 2.0],
                     [3.0, 6.0],
                     [5.0, 4.0],
                     [7.0, 8.0]])


def base_noise():
    return np.array([[0.5, 0.25],
                     [0.25, 1.0]])


# mean = [(1+3+5+7)/4, (2+6+4+8)/4] = [4, 5]
BASE_MEAN = np.array([4.0, 5.0])
# deviations: (-3,-3), (-1,1), (1,-1), (3,3)
# xx = (9+1+1+9)/4 = 5, yy = (9+1+1+9)/4 = 5, xy = (9-1-1+9)/4 = 4
BASE_SPREAD = np.array([[5.0, 4.0],
                        [4.0, 5.0]])
# spread + Q = [[5+0.5, 4+0.25], [4+0.25, 5+1]]
BASE_COV = np.array([[5.5, 4.25],
                     [4.25, 6.0]])


def check(result, expected_mean, expected_cov):
    mean, cov = result
    n = len(expected_mean)
    assert np.asarray(mean).size == n
    assert np.asarray(cov).shape == (n, n)
    assert_allclose(np.ravel(mean), expected_mean, rtol=1e-6)
    assert_allclose(cov, expected_cov, rtol=1e-6)


def test_mean_and_covariance_with_noise():
    check(ckf_transform(base_points(), base_noise()), BASE_MEAN, BASE_COV)


def test_zero_noise_gives_spread_of_points():
    # Q = 0, so the covariance is the equally weighted spread (divisor 4, not 3)
    check(ckf_transform(base_points(), np.zeros((2, 2))), BASE_MEAN, BASE_SPREAD)


def test_recovers_moments_from_spherical_radial_points():
    mu = np.array([1.0, -2.0])
    # P = L L^T = [[2*2, 2*1], [1*2, 1*1 + 3*3]] = [[4, 2], [2, 10]]
    L = np.array([[2.0, 0.0],
                  [1.0, 3.0]])
    # 2n = 4 points: mu +/- sqrt(n) * column i of L
    offsets = np.sqrt(2.0) * L.T
    Xs = np.vstack([mu + offsets, mu - offsets])
    Q = np.array([[1.0, 0.5],
                  [0.5, 2.0]])
    # P + Q = [[4+1, 2+0.5], [2+0.5, 10+2]]
    expected_cov = np.array([[5.0, 2.5],
                             [2.5, 12.0]])
    check(ckf_transform(Xs, Q), mu, expected_cov)


def test_one_dimensional_state():
    Xs = np.array([[2.0],
                   [8.0]])
    Q = np.array([[0.5]])
    # mean = (2+8)/2 = 5; cov = ((-3)^2 + 3^2)/2 + 0.5 = 9.5
    check(ckf_transform(Xs, Q), np.array([5.0]), np.array([[9.5]]))


def test_three_dimensional_state():
    Xs = np.array([[4.0, 3.0, 5.0],
                   [2.0, 3.0, 4.0],
                   [1.0, 5.0, 4.0],
                   [1.0, 1.0, 2.0],
                   [3.0, 4.0, 3.0],
                   [1.0, 2.0, 0.0]])
    Q = np.array([[1.0, 0.1, 0.2],
                  [0.1, 2.0, 0.3],
                  [0.2, 0.3, 3.0]])
    # mean = [12/6, 18/6, 18/6] = [2, 3, 3]
    # deviations: (2,0,2), (0,0,1), (-1,2,1), (-1,-2,-1), (1,1,0), (-1,-1,-3)
    # sums: xx = 4+0+1+1+1+1 = 8,  yy = 0+0+4+4+1+1 = 10, zz = 4+1+1+1+0+9 = 16
    #       xy = 0+0-2+2+1+1 = 2,   xz = 4+0-1+1+0+3 = 7,  yz = 0+0+2+2+0+3 = 7
    # covariance = sums/6 + Q
    expected_cov = np.array([
        [8/6 + 1.0, 2/6 + 0.1, 7/6 + 0.2],
        [2/6 + 0.1, 10/6 + 2.0, 7/6 + 0.3],
        [7/6 + 0.2, 7/6 + 0.3, 16/6 + 3.0]])
    check(ckf_transform(Xs, Q), np.array([2.0, 3.0, 3.0]), expected_cov)


def test_very_small_values():
    s = 1e-12
    # mean scales by s; covariance and Q scale by s^2 = 1e-24
    check(ckf_transform(base_points() * s, base_noise() * s**2),
          BASE_MEAN * s,     # [4e-12, 5e-12]
          BASE_COV * s**2)   # [[5.5e-24, 4.25e-24], [4.25e-24, 6e-24]]


def test_very_large_values():
    s = 1e12
    # mean scales by s; covariance and Q scale by s^2 = 1e24
    check(ckf_transform(base_points() * s, base_noise() * s**2),
          BASE_MEAN * s,     # [4e12, 5e12]
          BASE_COV * s**2)   # [[5.5e24, 4.25e24], [4.25e24, 6e24]]


def test_second_call_with_new_noise():
    Xs = base_points()
    ckf_transform(Xs, base_noise())
    # spread + 2Q = [[5+1, 4+0.5], [4+0.5, 5+2]]
    expected_cov = np.array([[6.0, 4.5],
                             [4.5, 7.0]])
    check(ckf_transform(Xs, 2 * base_noise()), BASE_MEAN, expected_cov)


def test_second_call_after_changing_points_in_place():
    Xs = base_points()
    Q = base_noise()
    ckf_transform(Xs, Q)
    Xs *= 2.0
    # mean = 2*[4, 5] = [8, 10]
    # cov = 4*[[5, 4], [4, 5]] + Q = [[20.5, 16.25], [16.25, 21]]
    expected_cov = np.array([[20.5, 16.25],
                             [16.25, 21.0]])
    check(ckf_transform(Xs, Q), np.array([8.0, 10.0]), expected_cov)


# LOOKS WRONG: the return value is described as "covariance matrix of the cubature points", I would expect "covariance of the cubature points plus Q", because Q is the noise covariance that the additive-noise cubature transform adds.
# NOT SETTLED: the layout of the arrays is not given (the tests take Xs as points by rows and accept any mean shape of size n); is Xs (number of points, n), and is the mean returned as (n,) or (n, 1)?
