import numpy as np
import pytest
from scipy.linalg import sqrtm

from filterpy.kalman.sigma_points import JulierSigmaPoints


def assert_close(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_returns_2n_plus_1_points_of_dimension_n(n):
    points = JulierSigmaPoints(n, kappa=1.0)
    sigmas = points.sigma_points(np.zeros(n), np.eye(n))
    # 2n+1 points, one per row, each with n components
    assert np.asarray(sigmas).shape == (2 * n + 1, n)


def test_one_dimensional_points():
    points = JulierSigmaPoints(1, kappa=2.0)
    sigmas = points.sigma_points(np.array([5.0]), np.array([[4.0]]))
    # offset = sqrt((n + kappa) * P) = sqrt((1 + 2) * 4) = sqrt(12)
    expected = [[5.0],                  # x
                [5.0 + np.sqrt(12.0)],  # x + offset
                [5.0 - np.sqrt(12.0)]]  # x - offset
    assert_close(sigmas, expected)


def test_default_kappa_is_zero():
    points = JulierSigmaPoints(2)
    sigmas = points.sigma_points(np.array([1.0, -1.0]), np.diag([4.0, 9.0]))
    # (n + kappa) * P = (2 + 0) * diag(4, 9) = diag(8, 18)
    a = np.sqrt(8.0)
    b = np.sqrt(18.0)
    expected = [[1.0, -1.0],
                [1.0 + a, -1.0],
                [1.0, -1.0 + b],
                [1.0 - a, -1.0],
                [1.0, -1.0 - b]]
    assert_close(sigmas, expected)


def test_correlated_covariance_uses_upper_cholesky_rows():
    points = JulierSigmaPoints(2, kappa=1.0)
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 3.0]])
    sigmas = points.sigma_points(x, P)
    # (n + kappa) * P = 3 * P = [[12, 6], [6, 9]] = U.T @ U
    # U00 = sqrt(12)
    # U01 = 6 / sqrt(12) = sqrt(3)
    # U11 = sqrt(9 - 3) = sqrt(6)
    u00, u01, u11 = np.sqrt(12.0), np.sqrt(3.0), np.sqrt(6.0)
    expected = [[1.0, 2.0],
                [1.0 + u00, 2.0 + u01],  # x + row 0
                [1.0, 2.0 + u11],        # x + row 1
                [1.0 - u00, 2.0 - u01],  # x - row 0
                [1.0, 2.0 - u11]]        # x - row 1
    assert_close(sigmas, expected)


def test_negative_kappa_with_positive_n_plus_kappa():
    points = JulierSigmaPoints(4, kappa=-1.0)  # kappa = 3 - n = -1
    sigmas = points.sigma_points(np.zeros(4), np.eye(4))
    # offset = sqrt((4 - 1) * 1) = sqrt(3)
    offsets = np.sqrt(3.0) * np.eye(4)
    expected = np.vstack([np.zeros((1, 4)), offsets, -offsets])
    assert_close(sigmas, expected)


def test_sqrtm_as_sqrt_method():
    points = JulierSigmaPoints(2, kappa=-1.0, sqrt_method=sqrtm)
    x = np.array([10.0, 20.0])
    P = np.array([[5.0, 4.0], [4.0, 5.0]])
    sigmas = points.sigma_points(x, P)
    # (n + kappa) * P = 1 * P
    # symmetric root [[2, 1], [1, 2]]: squared = [[4+1, 2+2], [2+2, 1+4]] = P
    expected = [[10.0, 20.0],
                [12.0, 21.0],  # x + [2, 1]
                [11.0, 22.0],  # x + [1, 2]
                [8.0, 19.0],   # x - [2, 1]
                [9.0, 18.0]]   # x - [1, 2]
    assert_close(np.real(sigmas), expected)


@pytest.mark.parametrize("kappa", [0.0, 0.5, 2.0, -1.0])
def test_weighted_points_recover_mean_and_covariance(kappa):
    n = 3
    x = np.array([1.5, -2.0, 7.0])
    P = np.array([[4.0, 1.2, -0.5],
                  [1.2, 2.0, 0.3],
                  [-0.5, 0.3, 1.0]])
    points = JulierSigmaPoints(n, kappa=kappa)
    sigmas = np.asarray(points.sigma_points(x, P))
    # unscented transform of the identity must give back x and P
    mean = points.Wm @ sigmas
    d = sigmas - mean
    cov = d.T @ np.diag(points.Wc) @ d
    assert_close(mean, x)
    assert_close(cov, P)


def test_points_are_symmetric_about_mean():
    n = 3
    x = np.array([3.0, -4.0, 0.5])
    P = np.array([[2.0, 0.5, 0.1],
                  [0.5, 1.0, 0.2],
                  [0.1, 0.2, 3.0]])
    sigmas = np.asarray(JulierSigmaPoints(n, kappa=0.0).sigma_points(x, P))
    assert_close(sigmas[0], x)
    # (x + d_i) + (x - d_i) = 2x
    assert_close(sigmas[1:n + 1] + sigmas[n + 1:], np.tile(2 * x, (n, 1)))


def test_kappa_3_minus_n_matches_gaussian_fourth_moment():
    points = JulierSigmaPoints(1, kappa=2.0)  # kappa = 3 - n
    sigmas = np.asarray(points.sigma_points(np.array([0.0]), np.array([[4.0]])))
    fourth = points.Wm @ (sigmas[:, 0] ** 4)
    # Gaussian E[x^4] = 3 * var^2 = 3 * 16 = 48
    assert fourth == pytest.approx(48.0)


def test_custom_subtract_for_angles():
    def subtract(a, b):
        return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0

    points = JulierSigmaPoints(1, kappa=2.0, subtract=subtract)
    sigmas = np.asarray(points.sigma_points(np.array([179.0]),
                                            np.array([[4.0]])))
    assert sigmas.shape == (3, 1)
    # offsets from x are 0, +sqrt(3 * 4), -sqrt(3 * 4), compared on the circle
    expected = np.array([[0.0], [np.sqrt(12.0)], [-np.sqrt(12.0)]])
    assert_close(subtract(sigmas, 179.0), expected)


# LOOKS WRONG: num_sigmas is described as "Number of sigma points for each variable in the state x", I would expect the total number of sigma points (2n+1), because the class generates 2n+1 points for the whole n-dimensional state.

# NOT SETTLED: for a custom sqrt_method returning a matrix S that is neither triangular nor symmetric, should the offsets be the rows of S (S.T @ S = (n+kappa)P) or its columns (S @ S.T = (n+kappa)P)?
