import numpy as np
import pytest
from scipy.linalg import sqrtm

from filterpy.kalman.sigma_points import MerweScaledSigmaPoints


def assert_points(got, center, others, rtol=1e-6):
    """Row 0 is the mean; the other rows are matched in any order."""
    got = np.asarray(got, dtype=float)
    center = np.asarray(center, dtype=float)
    others = np.asarray(others, dtype=float)
    assert got.shape == (len(others) + 1, len(center))
    np.testing.assert_allclose(got[0], center, rtol=rtol, atol=0)
    remaining = list(got[1:])
    for row in others:
        matches = [i for i, r in enumerate(remaining)
                   if np.allclose(r, row, rtol=rtol, atol=0)]
        assert matches, "missing sigma point %r in %r" % (row, got)
        remaining.pop(matches[0])


def test_one_dimension():
    # n + lambda = alpha^2 (n + kappa) = 1 * (1 + 2) = 3
    # spread = sqrt(3 * 12) = 6
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=2.0)
    got = points.sigma_points(np.array([10.0]), np.array([[12.0]]))
    # 10 + 6 = 16, 10 - 6 = 4
    assert_points(got, [10.0], [[16.0], [4.0]])


def test_small_alpha():
    # n + lambda = (1e-3)^2 * (1 + 0) = 1e-6
    # spread = sqrt(1e-6 * 4) = 0.002
    points = MerweScaledSigmaPoints(1, alpha=1e-3, beta=2.0, kappa=0.0)
    got = points.sigma_points(np.array([10.0]), np.array([[4.0]]))
    # 10 + 0.002 = 10.002, 10 - 0.002 = 9.998
    assert_points(got, [10.0], [[10.002], [9.998]])


def test_correlated_covariance():
    # n + lambda = 1 * (2 + 2) = 4, so 4P = [[16, 8], [8, 12]]
    # upper U with U'U = 4P: [[4, 2], [0, sqrt(12 - 4)]]
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=2.0)
    got = points.sigma_points(np.array([10.0, 20.0]),
                              np.array([[4.0, 2.0], [2.0, 3.0]]))
    r8 = np.sqrt(8.0)
    assert_points(got, [10.0, 20.0], [
        [14.0, 22.0],        # (10 + 4, 20 + 2)
        [10.0, 20.0 + r8],   # (10 + 0, 20 + sqrt 8)
        [6.0, 18.0],         # (10 - 4, 20 - 2)
        [10.0, 20.0 - r8],   # (10 - 0, 20 - sqrt 8)
    ])


def test_weighted_points_recover_mean_and_covariance():
    x = np.array([1.0, -2.0, 3.0])
    P = np.array([[4.0, 1.0, 0.5],
                  [1.0, 3.0, 0.2],
                  [0.5, 0.2, 2.0]])
    points = MerweScaledSigmaPoints(3, alpha=0.5, beta=2.0, kappa=0.0)
    got = points.sigma_points(x, P)
    assert got.shape == (7, 3)  # 2*3 + 1 = 7
    mean = points.Wm @ got
    dev = got - x
    cov = dev.T @ np.diag(points.Wc) @ dev
    np.testing.assert_allclose(mean, x, rtol=1e-6)
    np.testing.assert_allclose(cov, P, rtol=1e-6)


def test_custom_sqrt_method():
    def symmetric_sqrt(M):
        return np.real(sqrtm(M))

    # n + lambda = 1 * (2 + 0) = 2, so 2P = [[10, 8], [8, 10]]
    # eigenvalues 18 and 2; symmetric root = [[a, b], [b, a]] with
    # a = (sqrt18 + sqrt2)/2 = 2 sqrt2, b = (sqrt18 - sqrt2)/2 = sqrt2
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=0.0,
                                    sqrt_method=symmetric_sqrt)
    got = points.sigma_points(np.array([10.0, 20.0]),
                              np.array([[5.0, 4.0], [4.0, 5.0]]))
    a = 2 * np.sqrt(2.0)
    b = np.sqrt(2.0)
    assert_points(got, [10.0, 20.0], [
        [10.0 + a, 20.0 + b],
        [10.0 + b, 20.0 + a],
        [10.0 - a, 20.0 - b],
        [10.0 - b, 20.0 - a],
    ])


def test_custom_subtract_wraps_angle():
    def subtract(x, y):
        return np.mod(x - y, 360.0)

    # n + lambda = 1, spread = sqrt(1 * 4) = 2
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=0.0,
                                    subtract=subtract)
    got = points.sigma_points(np.array([1.0]), np.array([[4.0]]))
    # 1 + 2 = 3, (1 - 2) mod 360 = 359
    assert_points(got, [1.0], [[3.0], [359.0]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_extreme_scales(scale):
    # n + lambda = 4; x scales by s and P by s^2
    # U = s * [[4, 2], [0, sqrt 8]]
    points = MerweScaledSigmaPoints(2, alpha=1.0, beta=2.0, kappa=2.0)
    x = np.array([10.0, 20.0]) * scale
    P = np.array([[4.0, 2.0], [2.0, 3.0]]) * scale**2
    got = points.sigma_points(x, P)
    r8 = np.sqrt(8.0)
    expected = np.array([
        [14.0, 22.0],        # (10 + 4, 20 + 2)
        [10.0, 20.0 + r8],   # (10 + 0, 20 + sqrt 8)
        [6.0, 18.0],         # (10 - 4, 20 - 2)
        [10.0, 20.0 - r8],   # (10 - 0, 20 - sqrt 8)
    ]) * scale
    assert_points(got, x, expected)


def test_second_call_with_new_mean_and_covariance():
    # n + lambda = 1 * (1 + 0) = 1
    points = MerweScaledSigmaPoints(1, alpha=1.0, beta=2.0, kappa=0.0)
    first = points.sigma_points(np.array([5.0]), np.array([[4.0]]))
    # 5 +/- sqrt(4) = 7, 3
    assert_points(first, [5.0], [[7.0], [3.0]])

    second = points.sigma_points(np.array([50.0]), np.array([[4.0]]))
    # 50 +/- 2 = 52, 48
    assert_points(second, [50.0], [[52.0], [48.0]])

    third = points.sigma_points(np.array([50.0]), np.array([[9.0]]))
    # 50 +/- sqrt(9) = 53, 47
    assert_points(third, [50.0], [[53.0], [47.0]])


# LOOKS WRONG: "359-1 degrees is 2, not 358", I would expect -2, because 359 - 1 = 358, which is equivalent to -2 degrees.
# LOOKS WRONG: num_sigmas is the "Number of sigma points for each variable in the state x", I would expect the total number of sigma points, because the class generates 2n+1 for the whole state.
# LOOKS WRONG: kappa is documented as "default=0.0", I would expect kappa=0.0 in the constructor, because the signature shown gives it no default.
# NOT SETTLED: the order of the 2n non-central sigma points is not stated (the tests accept any order); which rows hold the positive and negative offsets?
