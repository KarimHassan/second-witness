import numpy as np
import pytest
from scipy.linalg import cholesky, sqrtm

from filterpy.kalman.sigma_points import JulierSigmaPoints


def assert_close(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_scalar_inputs_one_dimension():
    sigmas = JulierSigmaPoints(1, kappa=2.0).sigma_points(5, 9)
    s = np.sqrt(27.0)  # (n + kappa) * P = (1 + 2) * 9 = 27
    assert_close(sigmas, [[5.0],       # x
                          [5.0 + s],   # 5 + sqrt(27)
                          [5.0 - s]])  # 5 - sqrt(27)


def test_two_dimensions_diagonal_covariance():
    sigmas = JulierSigmaPoints(2, kappa=2.0).sigma_points([5, 2], 9 * np.eye(2))
    # (2 + 2) * 9 = 36, sqrt = 6
    assert_close(sigmas, [[5, 2],    # x
                          [11, 2],   # 5 + 6, 2
                          [5, 8],    # 5, 2 + 6
                          [-1, 2],   # 5 - 6, 2
                          [5, -4]])  # 5, 2 - 6


def test_default_kappa_is_zero():
    sigmas = JulierSigmaPoints(2).sigma_points([0, 0], 2 * np.eye(2))
    # (2 + 0) * 2 = 4, sqrt = 2
    assert_close(sigmas, [[0, 0], [2, 0], [0, 2], [-2, 0], [0, -2]])


def test_correlated_covariance_uses_upper_triangular_factor():
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    sigmas = JulierSigmaPoints(2, kappa=1.0).sigma_points(x, P)
    # (n + kappa) P = 3P = [[12, 6], [6, 15]]
    a = np.sqrt(12.0)  # U11 = sqrt(12)
    b = np.sqrt(3.0)   # U12 = 6 / sqrt(12) = sqrt(3)
    c = np.sqrt(12.0)  # U22 = sqrt(15 - 3)
    assert_close(sigmas, [[1, 2],
                          [1 + a, 2 + b],  # x + row 0 of U
                          [1, 2 + c],      # x + row 1 of U
                          [1 - a, 2 - b],  # x - row 0 of U
                          [1, 2 - c]])     # x - row 1 of U


def test_three_dimensions_exact_factor():
    x = np.array([10.0, 20.0, 30.0])
    # P = V'V with V = [[1,2,3],[0,1,4],[0,0,2]]
    P = np.array([[1.0, 2.0, 3.0], [2.0, 5.0, 10.0], [3.0, 10.0, 29.0]])
    sigmas = JulierSigmaPoints(3, kappa=1.0).sigma_points(x, P)
    # (3 + 1) P = U'U with U = 2V = [[2,4,6],[0,2,8],[0,0,4]]
    assert_close(sigmas, [[10, 20, 30],
                          [12, 24, 36],   # x + [2,4,6]
                          [10, 22, 38],   # x + [0,2,8]
                          [10, 20, 34],   # x + [0,0,4]
                          [8, 16, 24],    # x - [2,4,6]
                          [10, 18, 22],   # x - [0,2,8]
                          [10, 20, 26]])  # x - [0,0,4]


def test_scalar_covariance_is_identity_times_p():
    sigmas = JulierSigmaPoints(3, kappa=1.0).sigma_points([1, 2, 3], 4)
    # (3 + 1) * 4 = 16, sqrt = 4
    assert_close(sigmas, [[1, 2, 3],
                          [5, 2, 3], [1, 6, 3], [1, 2, 7],
                          [-3, 2, 3], [1, -2, 3], [1, 2, -1]])


def test_negative_kappa():
    sigmas = JulierSigmaPoints(4, kappa=-1.0).sigma_points(np.zeros(4), 3)
    # (4 - 1) * 3 = 9, sqrt = 3
    expected = np.vstack([np.zeros((1, 4)), 3 * np.eye(4), -3 * np.eye(4)])
    assert_close(sigmas, expected)


@pytest.mark.parametrize("sqrt_method", [None, cholesky, sqrtm])
def test_spread_matches_covariance(sqrt_method):
    x = np.array([-1.0, 0.5, 2.0])
    P = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    points = JulierSigmaPoints(3, kappa=0.5, sqrt_method=sqrt_method)
    sigmas = np.real_if_close(points.sigma_points(x, P))
    assert sigmas.shape == (7, 3)  # (2*3 + 1, 3)
    assert_close(sigmas[0], x)
    d = sigmas[1:] - x
    assert_close(d[:3], -d[3:])  # plus and minus points are symmetric
    # both halves contribute (n + kappa) P, so d'd = 2 * 3.5 * P = 7P
    assert_close(d.T @ d, 7 * P)


def test_custom_sqrt_method_is_used():
    def symmetric_sqrt(A):
        values, vectors = np.linalg.eigh(A)
        return vectors @ np.diag(np.sqrt(values)) @ vectors.T

    points = JulierSigmaPoints(2, kappa=0.0, sqrt_method=symmetric_sqrt)
    sigmas = points.sigma_points([0, 0], np.array([[2.5, 1.5], [1.5, 2.5]]))
    # 2P = [[5, 3], [3, 5]], whose symmetric root is
    # [[a, b], [b, a]] with a^2 + b^2 = 5 and 2ab = 3
    a = (np.sqrt(8.0) + np.sqrt(2.0)) / 2  # eigenvalues of 2P are 8 and 2
    b = (np.sqrt(8.0) - np.sqrt(2.0)) / 2
    assert_close(sigmas, [[0, 0], [a, b], [b, a], [-a, -b], [-b, -a]])


def test_custom_subtract_for_angles():
    def subtract(a, b):
        return np.mod(np.subtract(a, b), 360.0)

    points = JulierSigmaPoints(1, kappa=0.0, subtract=subtract)
    sigmas = points.sigma_points(1.0, 16)
    # (1 + 0) * 16 = 16, sqrt = 4
    assert sigmas.shape == (3, 1)
    assert_close(sigmas[2], [357.0])  # (1 - 4) mod 360
    assert_close(np.mod(sigmas[:2], 360.0), [[1.0], [5.0]])  # x, 1 + 4


# LOOKS WRONG: the examples `sigma_points(5, 9, 2)` and `sigma_points([5, 2], 9*eye(2), 2)` pass kappa as a third argument, but I would expect two, since the signature is `sigma_points(x, P)` and kappa is set in the constructor.
# LOOKS WRONG: `kappa : float` is listed under the parameters of `sigma_points`, but it should be documented only on the constructor, since the method does not accept it.
# NOT SETTLED: with a custom `subtract`, should the plus points also go through it (as `subtract(x, -row)`, and so be wrapped) or use ordinary addition?
