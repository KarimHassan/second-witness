import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import JulierSigmaPoints


def _canonical(points):
    """Keep the centre point first and sort the rest, so their order is not tested."""
    points = np.asarray(points, dtype=float)
    rest = points[1:]
    order = np.lexsort(rest.T[::-1])
    return np.vstack([points[:1], rest[order]])


def _assert_points(got, expected, rtol=1e-6):
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(_canonical(got), _canonical(expected),
                               rtol=rtol, atol=0)


# Shared case: n=2, kappa=1, so (n+kappa) = 3
X = np.array([1.0, 2.0])
P = np.array([[4.0, 2.0],
              [2.0, 5.0]])
# 3*P = [[12, 6], [6, 15]]; upper U with U.T @ U = 3*P:
# U00 = sqrt(12), U01 = 6/sqrt(12) = sqrt(3), U11 = sqrt(15 - 3) = sqrt(12)
A = np.sqrt(12.0)
B = np.sqrt(3.0)
EXPECTED = np.array([
    [1.0, 2.0],          # x
    [1.0 + A, 2.0 + B],  # x + U[0]
    [1.0, 2.0 + A],      # x + U[1] = [1 + 0, 2 + sqrt(12)]
    [1.0 - A, 2.0 - B],  # x - U[0]
    [1.0, 2.0 - A],      # x - U[1] = [1 - 0, 2 - sqrt(12)]
])


def test_one_dimension():
    s = JulierSigmaPoints(1, kappa=2.0)
    got = s.sigma_points(np.array([5.0]), np.array([[3.0]]))
    # sqrt((1 + 2) * 3) = 3, so the points are 5, 5+3=8, 5-3=2
    _assert_points(got, np.array([[5.0], [8.0], [2.0]]))


def test_two_dimensions_correlated():
    s = JulierSigmaPoints(2, kappa=1.0)
    _assert_points(s.sigma_points(X, P), EXPECTED)


def test_default_kappa_is_zero():
    s = JulierSigmaPoints(2)
    got = s.sigma_points(np.array([10.0, 20.0]), np.diag([8.0, 18.0]))
    # (2 + 0) * diag(8, 18) = diag(16, 36); square root diag(4, 6)
    expected = np.array([[10.0, 20.0],
                         [14.0, 20.0],   # 10 + 4
                         [10.0, 26.0],   # 20 + 6
                         [6.0, 20.0],    # 10 - 4
                         [10.0, 14.0]])  # 20 - 6
    _assert_points(got, expected)


def test_number_of_points_matches_weights():
    s = JulierSigmaPoints(3, kappa=0.5)
    got = s.sigma_points(np.array([1.0, 2.0, 3.0]), np.eye(3))
    # 2*3 + 1 = 7
    assert got.shape == (7, 3)
    assert s.num_sigmas() == 7
    assert len(s.Wm) == 7
    assert len(s.Wc) == 7


@pytest.mark.parametrize("kappa", [0.0, 1.0, -1.0, 0.5])
def test_weighted_points_recover_mean_and_covariance(kappa):
    x = np.array([1.0, -2.0, 3.0])
    cov = np.array([[4.0, 1.2, 0.8],
                    [1.2, 3.0, 0.5],
                    [0.8, 0.5, 2.0]])
    s = JulierSigmaPoints(3, kappa=kappa)
    pts = s.sigma_points(x, cov)
    # the unscented transform of the identity must give back x and P
    mean = s.Wm @ pts
    d = pts - mean
    np.testing.assert_allclose(mean, x, rtol=1e-9)
    np.testing.assert_allclose(d.T @ np.diag(s.Wc) @ d, cov, rtol=1e-9)


def test_very_small_values():
    k = 1e-12
    s = JulierSigmaPoints(2, kappa=1.0)
    got = s.sigma_points(X * k, P * k**2)
    # changing units scales x by k, P by k^2, and so every point by k
    _assert_points(got, EXPECTED * k)


def test_very_large_values():
    k = 1e12
    s = JulierSigmaPoints(2, kappa=1.0)
    got = s.sigma_points(X * k, P * k**2)
    # changing units scales x by k, P by k^2, and so every point by k
    _assert_points(got, EXPECTED * k)


def test_second_call_with_new_covariance_and_mean():
    s = JulierSigmaPoints(2, kappa=1.0)
    _assert_points(s.sigma_points(X, P), EXPECTED)

    got = s.sigma_points(X, 4.0 * P)
    # 4*P doubles the square root: x + 2*(EXPECTED - x)
    _assert_points(got, X + 2.0 * (EXPECTED - X))

    new_x = np.array([100.0, 200.0])
    got = s.sigma_points(new_x, P)
    # same offsets about the new mean
    _assert_points(got, new_x + (EXPECTED - X))


def test_second_call_does_not_change_first_result():
    s = JulierSigmaPoints(2, kappa=1.0)
    first = s.sigma_points(X, P)
    s.sigma_points(X + 50.0, 9.0 * P)
    _assert_points(first, EXPECTED)


def test_explicit_scipy_cholesky():
    s = JulierSigmaPoints(2, kappa=1.0, sqrt_method=scipy.linalg.cholesky)
    _assert_points(s.sigma_points(X, P), EXPECTED)


def test_sqrtm_as_square_root():
    s = JulierSigmaPoints(2, kappa=1.0, sqrt_method=scipy.linalg.sqrtm)
    pts = np.real_if_close(s.sigma_points(X, P))
    d = pts - X
    np.testing.assert_allclose(pts[0], X, rtol=1e-9)
    np.testing.assert_allclose(s.Wm @ pts, X, rtol=1e-9)
    np.testing.assert_allclose(d.T @ np.diag(s.Wc) @ d, P, rtol=1e-9)


def test_custom_subtract_with_angles():
    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0

    def subtract(a, b):
        return wrap(np.asarray(a) - np.asarray(b))

    s = JulierSigmaPoints(1, kappa=2.0, subtract=subtract)
    got = s.sigma_points(np.array([179.0]), np.array([[3.0]]))
    # offsets are sqrt(3*3) = 3: angles 179, 182 (the same as -178), 176
    expected = np.array([[179.0], [182.0], [176.0]])
    error = wrap(_canonical(wrap(got - 179.0)) - _canonical(expected - 179.0))
    np.testing.assert_allclose(error, 0.0, rtol=0, atol=1e-9)


# LOOKS WRONG: num_sigmas is described as "Number of sigma points for each variable in the state x", but I would expect the total number of sigma points, 2n+1, because the class generates 2n+1 points for the whole state.

# NOT SETTLED: the order of the non-centre sigma points (and rows versus columns for a non-triangular, non-symmetric square root) is not stated; in what order should they be returned?
# NOT SETTLED: with a custom subtract for angles, should the returned sigma points be wrapped into the same range as the input, given that no addition function can be supplied?
