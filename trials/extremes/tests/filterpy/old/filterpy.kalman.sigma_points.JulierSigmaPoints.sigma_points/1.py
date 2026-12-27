import numpy as np
import pytest

from filterpy.kalman.sigma_points import JulierSigmaPoints


def check(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_scalar_inputs():
    points = JulierSigmaPoints(n=1, kappa=2.0).sigma_points(5, 9)
    s = np.sqrt(27.0)  # sqrt((n+kappa)P) = sqrt((1+2)*9)
    # x, x+s, x-s, with shape (2n+1, n) = (3, 1)
    check(points, [[5.0], [5.0 + s], [5.0 - s]])


def test_default_kappa_is_zero():
    points = JulierSigmaPoints(n=1).sigma_points(1, 4)
    # sqrt((1+0)*4) = 2, so 1, 1+2=3, 1-2=-1
    check(points, [[1.0], [3.0], [-1.0]])


def test_scalar_covariance_is_identity_times_scalar():
    points = JulierSigmaPoints(n=2, kappa=2.0).sigma_points([5, 2], 9)
    # sqrt((2+2) * 9*I) = 6*I
    check(points, [[5, 2],
                   [11, 2],   # [5+6, 2]
                   [5, 8],    # [5, 2+6]
                   [-1, 2],   # [5-6, 2]
                   [5, -4]])  # [5, 2-6]


def test_correlated_covariance_default_cholesky():
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 3.0]])
    points = JulierSigmaPoints(n=2, kappa=1.0).sigma_points(x, P)
    # A = (2+1)P = [[12, 6], [6, 9]] = U.T @ U, with U upper triangular
    # U00 = sqrt(12), U01 = 6/sqrt(12) = sqrt(3), U11 = sqrt(9-3) = sqrt(6)
    a, b, c = np.sqrt(12.0), np.sqrt(3.0), np.sqrt(6.0)
    check(points, [[1, 2],
                   [1 + a, 2 + b],  # x + row 0
                   [1, 2 + c],      # x + row 1
                   [1 - a, 2 - b],  # x - row 0
                   [1, 2 - c]])     # x - row 1


@pytest.mark.parametrize("kappa", [-1.0, 0.0, 0.5, 3.0])
def test_points_reproduce_mean_and_covariance(kappa):
    n = 3
    x = np.array([1.0, -2.0, 0.5])
    P = np.array([[4.0, 1.0, 0.5],
                  [1.0, 3.0, 0.2],
                  [0.5, 0.2, 2.0]])
    points = JulierSigmaPoints(n=n, kappa=kappa).sigma_points(x, P)

    assert points.shape == (7, 3)  # (2*3+1, 3)
    check(points[0], x)
    # (x + d_k) + (x - d_k) = 2x
    check(points[1:n+1] + points[n+1:], np.tile(2 * x, (n, 1)))
    d = points[1:] - x
    # sum over +/- rows of d d^T = 2 (n+kappa) P
    np.testing.assert_allclose(d.T @ d, 2 * (n + kappa) * P, rtol=1e-12)


def test_custom_symmetric_sqrt_method():
    def symmetric_sqrt(A):
        values, vectors = np.linalg.eigh(A)
        return vectors @ np.diag(np.sqrt(values)) @ vectors.T

    sigmas = JulierSigmaPoints(n=2, kappa=0.0, sqrt_method=symmetric_sqrt)
    points = sigmas.sigma_points([0, 0], np.array([[2.5, 1.5], [1.5, 2.5]]))
    # A = 2P = [[5, 3], [3, 5]]; eigenvalues 8 and 2
    # symmetric root: diagonal (sqrt8+sqrt2)/2, off-diagonal (sqrt8-sqrt2)/2
    p = (np.sqrt(8.0) + np.sqrt(2.0)) / 2
    q = (np.sqrt(8.0) - np.sqrt(2.0)) / 2
    check(points, [[0, 0], [p, q], [q, p], [-p, -q], [-q, -p]])


def test_custom_subtract_wraps_angle():
    def angle_difference(a, b):
        return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0

    sigmas = JulierSigmaPoints(n=1, kappa=2.0, subtract=angle_difference)
    points = sigmas.sigma_points(-179.0, 3.0)
    # offset = sqrt((1+2)*3) = 3
    # x, x+3 = -176, x-3 = -182, which wraps to 178
    check(points, [[-179.0], [-176.0], [178.0]])


# LOOKS WRONG: the examples call sigma_points(5, 9, 2) and sigma_points([5, 2], 9*eye(2), 2), but I would expect sigma_points(x, P), because the signature takes no third argument and kappa is set in the constructor.
# LOOKS WRONG: kappa is listed under the parameters of sigma_points, but I would expect it only under the constructor, because the method does not accept it.

# NOT SETTLED: subtract is defined only as a difference, so should the x + offset points also respect the custom state arithmetic (for example, wrap angles) when they cross the boundary?
# NOT SETTLED: for a custom sqrt_method returning a non-symmetric, non-triangular root S, should the offsets be the rows of S (S.T @ S = A) or its columns (S @ S.T = A)?
