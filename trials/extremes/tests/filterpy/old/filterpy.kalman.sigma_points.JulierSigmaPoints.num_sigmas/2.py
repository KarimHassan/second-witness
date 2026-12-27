import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import JulierSigmaPoints


def julier_weights(n, kappa):
    # Julier and Uhlmann: W0 = kappa/(n+kappa), Wi = 1/(2(n+kappa)) for i = 1..2n
    w = np.full(2 * n + 1, 1.0 / (2.0 * (n + kappa)))
    w[0] = kappa / (n + kappa)
    return w


def test_one_dimensional_points():
    sp = JulierSigmaPoints(n=1, kappa=2.0)
    result = sp.sigma_points(np.array([5.0]), np.array([[3.0]]))
    # offset = sqrt((1+2)*3) = 3
    # points = 5, 5+3 = 8, 5-3 = 2
    expected = np.array([[5.0], [8.0], [2.0]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_diagonal_covariance():
    sp = JulierSigmaPoints(n=2, kappa=2.0)
    result = sp.sigma_points(np.array([10.0, 20.0]), np.diag([1.0, 4.0]))
    # (n+kappa)P = 4*diag(1, 4) = diag(4, 16), square root = diag(2, 4)
    expected = np.array([
        [10.0, 20.0],  # mean
        [12.0, 20.0],  # 10+2, 20+0
        [10.0, 24.0],  # 10+0, 20+4
        [8.0, 20.0],   # 10-2, 20-0
        [10.0, 16.0],  # 10-0, 20-4
    ])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_correlated_covariance_uses_upper_triangular_rows():
    sp = JulierSigmaPoints(n=2, kappa=1.0)
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    result = sp.sigma_points(x, P)
    # (n+kappa)P = [[12, 6], [6, 15]]
    # U00 = sqrt(12), U01 = 6/sqrt(12) = sqrt(3), U11 = sqrt(15-3) = sqrt(12)
    a = np.sqrt(12.0)
    b = np.sqrt(3.0)
    expected = np.array([
        [1.0, 2.0],          # mean
        [1.0 + a, 2.0 + b],  # x + U row 0
        [1.0, 2.0 + a],      # x + U row 1
        [1.0 - a, 2.0 - b],  # x - U row 0
        [1.0, 2.0 - a],      # x - U row 1
    ])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_default_kappa_is_zero():
    sp = JulierSigmaPoints(n=3)
    result = sp.sigma_points(np.zeros(3), 3.0 * np.eye(3))
    # (3+0)*3I = 9I, square root = 3I
    expected = np.vstack([np.zeros(3), 3.0 * np.eye(3), -3.0 * np.eye(3)])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_negative_kappa():
    sp = JulierSigmaPoints(n=4, kappa=-1.0)  # kappa = 3 - n
    result = sp.sigma_points(np.ones(4), 3.0 * np.eye(4))
    # (4-1)*3I = 9I, square root = 3I
    # points = 1, 1+3 = 4 on the diagonal, 1-3 = -2 on the diagonal
    expected = np.vstack([
        np.ones(4),
        np.ones(4) + 3.0 * np.eye(4),
        np.ones(4) - 3.0 * np.eye(4),
    ])
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("n,kappa", [(1, 0.0), (2, 1.0), (3, 0.0), (5, -2.0), (4, 2.5)])
def test_points_reproduce_mean_and_covariance(n, kappa):
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n))
    P = A @ A.T + n * np.eye(n)
    x = rng.standard_normal(n)

    result = JulierSigmaPoints(n=n, kappa=kappa).sigma_points(x, P)

    assert result.shape == (2 * n + 1, n)  # 2n+1 points of dimension n
    W = julier_weights(n, kappa)
    mean = W @ result
    d = result - x
    cov = d.T @ np.diag(W) @ d
    np.testing.assert_allclose(mean, x, atol=1e-10)
    np.testing.assert_allclose(cov, P, atol=1e-10)


def test_kappa_three_minus_n_matches_gaussian_fourth_moment():
    sp = JulierSigmaPoints(n=1, kappa=2.0)
    result = sp.sigma_points(np.array([0.0]), np.array([[4.0]]))
    fourth = julier_weights(1, 2.0) @ result[:, 0] ** 4
    # Gaussian fourth central moment = 3*sigma^4 = 3*4^2 = 48
    assert fourth == pytest.approx(48.0)


def test_custom_sqrt_method_sqrtm():
    sp = JulierSigmaPoints(n=2, kappa=0.0, sqrt_method=scipy.linalg.sqrtm)
    result = sp.sigma_points(np.array([0.0, 0.0]), np.array([[2.5, 2.0], [2.0, 2.5]]))
    # (n+kappa)P = [[5, 4], [4, 5]]
    # symmetric square root = [[2, 1], [1, 2]], since its square is [[5, 4], [4, 5]]
    expected = np.array([
        [0.0, 0.0],
        [2.0, 1.0],
        [1.0, 2.0],
        [-2.0, -1.0],
        [-1.0, -2.0],
    ])
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_custom_subtract_handles_angle_wraparound():
    def subtract(a, b):
        return np.mod(a - b, 360.0)

    sp = JulierSigmaPoints(n=1, kappa=0.0, subtract=subtract)
    result = sp.sigma_points(np.array([1.0]), np.array([[4.0]]))
    # offset = sqrt(1*4) = 2
    # minus point = (1-2) mod 360 = 359
    assert result[2, 0] == pytest.approx(359.0)
    # center = 1, plus point = 1+2 = 3, compared as angles
    np.testing.assert_allclose(np.mod(result[:2, 0], 360.0), [1.0, 3.0], atol=1e-12)


# LOOKS WRONG: num_sigmas is described as "Number of sigma points for each variable in the state x", I would expect the total number of sigma points, because the class states 2n+1 for the whole n-dimensional state.

# NOT SETTLED: The method does not document the accepted forms of x and P; is a scalar P allowed when n > 1, and if so does it mean a variance on every diagonal element (P*I) or something else?
