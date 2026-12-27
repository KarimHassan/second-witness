import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import MerweScaledSigmaPoints


def assert_points(got, expected, rtol=1e-6):
    """Row 0 must be the mean (it carries the distinct weight Wm[0]).
    The other rows all share one weight, so their order is not checked."""
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got[0], expected[0], rtol=rtol, atol=0)
    unused = list(range(1, len(got)))
    for row in expected[1:]:
        match = next(
            (i for i in unused if np.allclose(got[i], row, rtol=rtol, atol=0)),
            None,
        )
        assert match is not None, "missing sigma point %r in %r" % (row, got)
        unused.remove(match)


def test_one_dimensional_state():
    points = MerweScaledSigmaPoints(n=1, alpha=1.0, beta=2.0, kappa=2.0)
    got = points.sigma_points(np.array([5.0]), np.array([[3.0]]))
    # n + lambda = alpha^2 (n + kappa) = 1 * 3 = 3; offset = sqrt(3 * 3) = 3
    expected = [[5.0],
                [8.0],   # 5 + 3
                [2.0]]   # 5 - 3
    assert_points(got, expected)


def test_correlated_covariance_uses_upper_cholesky_rows():
    points = MerweScaledSigmaPoints(n=2, alpha=1.0, beta=2.0, kappa=2.0)
    x = np.array([10.0, 20.0])
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    # n + lambda = 1 * (2 + 2) = 4; 4P = [[16, 8], [8, 20]]
    # U'U = 4P: u00 = 4, u01 = 8/4 = 2, u11 = sqrt(20 - 4) = 4
    expected = [[10.0, 20.0],
                [14.0, 22.0],  # x + [4, 2]
                [10.0, 24.0],  # x + [0, 4]
                [6.0, 18.0],   # x - [4, 2]
                [10.0, 16.0]]  # x - [0, 4]
    assert_points(points.sigma_points(x, P), expected)


def test_alpha_and_kappa_set_the_spread():
    points = MerweScaledSigmaPoints(n=3, alpha=0.5, beta=2.0, kappa=1.0)
    x = np.array([1.0, -2.0, 7.0])
    P = np.diag([4.0, 9.0, 16.0])
    # n + lambda = 0.25 * (3 + 1) = 1; offsets = sqrt(diag P) = 2, 3, 4
    expected = [[1.0, -2.0, 7.0],
                [3.0, -2.0, 7.0],    # 1 + 2
                [1.0, 1.0, 7.0],     # -2 + 3
                [1.0, -2.0, 11.0],   # 7 + 4
                [-1.0, -2.0, 7.0],   # 1 - 2
                [1.0, -5.0, 7.0],    # -2 - 3
                [1.0, -2.0, 3.0]]    # 7 - 4
    assert_points(points.sigma_points(x, P), expected)


def test_weighted_points_recover_mean_and_covariance():
    points = MerweScaledSigmaPoints(n=3, alpha=0.1, beta=2.0, kappa=0.0)
    x = np.array([1.0, 2.0, 3.0])
    P = np.array([[4.0, 1.0, 0.5],
                  [1.0, 3.0, 0.2],
                  [0.5, 0.2, 2.0]])
    got = points.sigma_points(x, P)
    assert got.shape == (7, 3)  # 2 * 3 + 1 = 7 points
    # the unscented transform of the identity must return x and P
    np.testing.assert_allclose(points.Wm @ got, x, rtol=1e-8, atol=0)
    d = got - x
    np.testing.assert_allclose(d.T @ np.diag(points.Wc) @ d, P,
                               rtol=1e-8, atol=0)


def test_custom_sqrt_method():
    points = MerweScaledSigmaPoints(n=2, alpha=1.0, beta=2.0, kappa=2.0,
                                    sqrt_method=scipy.linalg.sqrtm)
    x = np.array([10.0, 20.0])
    P = np.array([[5.0, 4.0], [4.0, 5.0]])
    # n + lambda = 4; sqrtm(P) = [[2, 1], [1, 2]], so sqrtm(4P) = [[4, 2], [2, 4]]
    expected = [[10.0, 20.0],
                [14.0, 22.0],  # x + [4, 2]
                [12.0, 24.0],  # x + [2, 4]
                [6.0, 18.0],   # x - [4, 2]
                [8.0, 16.0]]   # x - [2, 4]
    assert_points(points.sigma_points(x, P), expected)


def test_custom_subtract_wraps_angles():
    def subtract(a, b):
        return (a - b) % 360.0

    points = MerweScaledSigmaPoints(n=1, alpha=1.0, beta=2.0, kappa=2.0,
                                    subtract=subtract)
    got = np.asarray(points.sigma_points(np.array([359.0]), np.array([[12.0]])))
    # n + lambda = 3; offset = sqrt(3 * 12) = 6
    # center 359; 359 + 6 = 365 -> 5; 359 - 6 = 353
    assert got.shape == (3, 1)
    np.testing.assert_allclose(got[0], [359.0], rtol=1e-9)
    np.testing.assert_allclose(np.sort(got[1:, 0] % 360.0), [5.0, 353.0],
                               rtol=1e-9)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(scale):
    points = MerweScaledSigmaPoints(n=2, alpha=1.0, beta=2.0, kappa=2.0)
    x = np.array([10.0, 20.0]) * scale
    P = np.array([[4.0, 2.0], [2.0, 5.0]]) * scale**2
    # same arithmetic as the correlated case, with U = [[4, 2], [0, 4]] * scale
    expected = np.array([[10.0, 20.0],
                         [14.0, 22.0],
                         [10.0, 24.0],
                         [6.0, 18.0],
                         [10.0, 16.0]]) * scale
    assert_points(points.sigma_points(x, P), expected)


def test_second_call_with_new_covariance_and_mean():
    points = MerweScaledSigmaPoints(n=1, alpha=1.0, beta=2.0, kappa=2.0)
    x = np.array([5.0])
    first = points.sigma_points(x, np.array([[3.0]]))

    second = points.sigma_points(x, np.array([[12.0]]))
    # offset = sqrt(3 * 12) = 6 -> 5, 11, -1
    assert_points(second, [[5.0], [11.0], [-1.0]])

    third = points.sigma_points(np.array([100.0]), np.array([[12.0]]))
    # 100, 100 + 6, 100 - 6
    assert_points(third, [[100.0], [106.0], [94.0]])

    # earlier result: offset = sqrt(3 * 3) = 3 -> 5, 8, 2
    assert_points(first, [[5.0], [8.0], [2.0]])


# LOOKS WRONG: "359-1 degreees is 2, not 358"; I would expect 359 - 1 = -2 (and 1 - 359 = 2), because the wrapped difference x - y is signed.
# LOOKS WRONG: num_sigmas is "Number of sigma points for each variable in the state x"; I would expect the total number of sigma points, 2n+1, for the whole state vector.
# LOOKS WRONG: kappa is documented as "default=0.0", but the signature __init__(n, alpha, beta, kappa, ...) gives it no default.
# LOOKS WRONG: the text cites [3], [4], [5] and [6] (the 2004 dissertation), but only [1] is listed, and [1] is itself the dissertation.
