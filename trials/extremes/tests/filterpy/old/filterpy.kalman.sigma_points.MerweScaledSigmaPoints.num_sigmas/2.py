import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import MerweScaledSigmaPoints

# The scaling comes from the source the class names (Van der Merwe, 2004):
#   lambda = alpha**2 * (n + kappa) - n
#   X_0 = x
#   X_i = x +/- (i-th row of U), where U.T @ U = (n + lambda) * P
# so n + lambda = alpha**2 * (n + kappa).


def assert_same_points(actual, expected, atol=1e-10):
    """Compare two sets of points without depending on their order."""
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    remaining = list(range(len(actual)))
    for point in expected:
        matches = [i for i in remaining
                   if np.allclose(actual[i], point, rtol=0, atol=atol)]
        assert matches, "missing sigma point {} in {}".format(point, actual)
        remaining.remove(matches[0])


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_returns_2n_plus_1_points_of_dimension_n(n):
    points = MerweScaledSigmaPoints(n, alpha=0.5, beta=2.0, kappa=0.0)
    sigmas = points.sigma_points(np.arange(n, dtype=float), np.eye(n))
    assert sigmas.shape == (2 * n + 1, n)  # one row per point


def test_first_point_is_the_mean():
    points = MerweScaledSigmaPoints(3, alpha=0.3, beta=2.0, kappa=0.0)
    x = np.array([1.0, -2.0, 3.0])
    sigmas = points.sigma_points(x, np.diag([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(sigmas[0], x)


def test_one_dimensional_values():
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    sigmas = points.sigma_points(np.array([5.0]), np.array([[3.0]]))
    # n + lambda = 1**2 * (1 + 2) = 3; offset = sqrt(3 * 3) = 3
    assert_same_points(sigmas, [[5.0],   # mean
                                [8.0],   # 5 + 3
                                [2.0]])  # 5 - 3


def test_correlated_covariance_uses_upper_triangular_factor():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=1.0)
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    sigmas = points.sigma_points(x, P)
    # n + lambda = 1 * (2 + 1) = 3; 3P = [[12, 6], [6, 15]]
    # U[0] = [sqrt(12), 6 / sqrt(12) = sqrt(3)]
    # U[1] = [0, sqrt(15 - 3) = sqrt(12)]
    a, b = np.sqrt(12.0), np.sqrt(3.0)
    assert_same_points(sigmas, [[1.0, 2.0],
                                [1.0 + a, 2.0 + b],
                                [1.0, 2.0 + a],
                                [1.0 - a, 2.0 - b],
                                [1.0, 2.0 - a]])


def test_alpha_scales_the_spread():
    points = MerweScaledSigmaPoints(2, alpha=0.5, beta=2.0, kappa=0.0)
    sigmas = points.sigma_points(np.zeros(2), np.diag([8.0, 18.0]))
    # n + lambda = 0.25 * 2 = 0.5
    # offsets: sqrt(0.5 * 8) = 2, sqrt(0.5 * 18) = 3
    assert_same_points(sigmas, [[0.0, 0.0],
                                [2.0, 0.0],
                                [0.0, 3.0],
                                [-2.0, 0.0],
                                [0.0, -3.0]])


def test_kappa_equal_to_3_minus_n():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=0.0, kappa=1.0)
    sigmas = points.sigma_points(np.array([10.0, -10.0]), np.eye(2))
    r = np.sqrt(3.0)  # n + lambda = 1 * (2 + 1) = 3
    assert_same_points(sigmas, [[10.0, -10.0],
                                [10.0 + r, -10.0],
                                [10.0, -10.0 + r],
                                [10.0 - r, -10.0],
                                [10.0, -10.0 - r]])


def test_beta_does_not_move_the_points():
    x = np.array([1.0, 2.0])
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    a = MerweScaledSigmaPoints(2, alpha=0.5, beta=0.0, kappa=0.0)
    b = MerweScaledSigmaPoints(2, alpha=0.5, beta=2.0, kappa=0.0)
    # beta describes the distribution and enters only the covariance weight
    np.testing.assert_allclose(a.sigma_points(x, P), b.sigma_points(x, P))


@pytest.mark.parametrize("alpha, beta, kappa", [
    (1.0, 2.0, 0.0),
    (0.5, 2.0, 0.0),
    (0.1, 2.0, 0.0),
    (1.0, 0.0, 0.0),
    (1e-3, 2.0, 0.0),
])
def test_weighted_points_recover_mean_and_covariance(alpha, beta, kappa):
    points = MerweScaledSigmaPoints(3, alpha=alpha, beta=beta, kappa=kappa)
    x = np.array([1.0, -2.0, 0.5])
    P = np.array([[4.0, 1.2, 0.6],
                  [1.2, 3.0, -0.8],
                  [0.6, -0.8, 2.0]])
    sigmas = points.sigma_points(x, P)
    mean = points.Wm @ sigmas
    diff = sigmas - mean
    cov = diff.T @ np.diag(points.Wc) @ diff
    # The sigma points must reproduce the moments they were built from.
    np.testing.assert_allclose(mean, x, rtol=0, atol=1e-6)
    np.testing.assert_allclose(cov, P, rtol=0, atol=1e-6)


def test_points_are_symmetric_about_the_mean():
    points = MerweScaledSigmaPoints(3, alpha=0.7, beta=2.0, kappa=0.0)
    x = np.array([3.0, 4.0, 5.0])
    P = np.array([[2.0, 0.3, 0.1],
                  [0.3, 1.0, 0.2],
                  [0.1, 0.2, 1.5]])
    sigmas = points.sigma_points(x, P)
    assert_same_points(2 * x - sigmas, sigmas)  # reflection through x


def test_custom_sqrt_method_is_used():
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=0.0,
                                    sqrt_method=scipy.linalg.sqrtm)
    P = np.array([[2.5, 1.5], [1.5, 2.5]])
    sigmas = points.sigma_points(np.zeros(2), P)
    # n + lambda = 2; 2P = [[5, 3], [3, 5]]
    # eigenvalues 8 and 2, so the symmetric root is
    # [[(sqrt8 + sqrt2)/2, (sqrt8 - sqrt2)/2], [..., ...]]
    a = (np.sqrt(8.0) + np.sqrt(2.0)) / 2
    b = (np.sqrt(8.0) - np.sqrt(2.0)) / 2
    assert_same_points(sigmas, [[0.0, 0.0],
                                [a, b],
                                [b, a],
                                [-a, -b],
                                [-b, -a]])


def test_custom_subtract_for_angles():
    def angle_diff(x, y):
        return (np.asarray(x) - np.asarray(y) + 180.0) % 360.0 - 180.0

    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0,
                                    subtract=angle_diff)
    x = np.array([179.0])
    sigmas = points.sigma_points(x, np.array([[12.0]]))
    # n + lambda = 3; offset = sqrt(3 * 12) = 6 degrees
    # compare as angular differences, so either wrapping of a point passes
    diffs = np.array([angle_diff(s, x) for s in sigmas])
    assert_same_points(diffs, [[0.0], [6.0], [-6.0]])


# LOOKS WRONG: "359-1 degreees is 2, not 358", I would expect -2 for x - y with x=359 and y=1, because 359 is 2 degrees behind 1.
# LOOKS WRONG: "kappa : float, default=0.0", I would expect `kappa=0.0` in the constructor, because the signature shown gives kappa no default.
# LOOKS WRONG: num_sigmas is the "Number of sigma points for each variable in the state x", I would expect the total number of sigma points, because there are 2n+1 for the whole state.
# LOOKS WRONG: the text cites [3], [4], [5] and [6], I would expect those entries under References, because only [1] is listed.

# NOT SETTLED: with a custom subtract for angles, should the returned sigma points be wrapped into a particular range, and how should addition be formed from subtract?
