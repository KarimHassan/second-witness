import numpy as np
import pytest

from filterpy.kalman.sigma_points import JulierSigmaPoints


def points(obj, x, P, n):
    """Return the sigma points with one point per row.

    The documentation does not state the array layout, so (n, 2n+1) is
    transposed. n and 2n+1 always differ, so this is unambiguous.
    """
    got = np.asarray(obj.sigma_points(x, P))
    if got.shape == (n, 2 * n + 1):
        got = got.T
    assert got.shape == (2 * n + 1, n)
    return got


# For P = [[4, 2], [2, 5]], n = 2, kappa = 1:
#   (n + kappa) P = [[12, 6], [6, 15]] = U^T U, with U upper triangular
#   U00 = sqrt(12); U01 = 6 / sqrt(12) = sqrt(3); U11 = sqrt(15 - 3) = sqrt(12)
# Julier's order is x, then x + each row of U, then x - each row of U.
R12 = np.sqrt(12.0)
R3 = np.sqrt(3.0)
EXPECTED_2D = np.array([
    [1.0, 2.0],              # x
    [1.0 + R12, 2.0 + R3],   # x + [sqrt(12), sqrt(3)]
    [1.0, 2.0 + R12],        # x + [0, sqrt(12)]
    [1.0 - R12, 2.0 - R3],   # x - [sqrt(12), sqrt(3)]
    [1.0, 2.0 - R12],        # x - [0, sqrt(12)]
])


def test_correlated_covariance_uses_rows_of_upper_cholesky():
    obj = JulierSigmaPoints(2, kappa=1.0)
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    np.testing.assert_allclose(points(obj, x, P, 2), EXPECTED_2D,
                               rtol=1e-10, atol=1e-12)


def test_default_kappa_is_zero():
    obj = JulierSigmaPoints(2)
    x = np.array([10.0, 20.0])
    P = np.diag([2.0, 8.0])
    # (2 + 0) P = diag(4, 16), so the square root is diag(2, 4)
    expected = np.array([
        [10.0, 20.0],
        [12.0, 20.0],  # 10 + 2
        [10.0, 24.0],  # 20 + 4
        [8.0, 20.0],   # 10 - 2
        [10.0, 16.0],  # 20 - 4
    ])
    np.testing.assert_allclose(points(obj, x, P, 2), expected, rtol=1e-10)


def test_one_dimensional_state():
    obj = JulierSigmaPoints(1, kappa=2.0)
    got = points(obj, np.array([5.0]), np.array([[3.0]]), 1)
    # sqrt((1 + 2) * 3) = 3, so the points are 5, 5 + 3, 5 - 3
    np.testing.assert_allclose(got, [[5.0], [8.0], [2.0]], rtol=1e-10)


def test_negative_kappa_three_minus_n():
    obj = JulierSigmaPoints(4, kappa=-1.0)
    x = np.array([1.0, 2.0, 3.0, 4.0])
    P = 3.0 * np.eye(4)
    # (4 - 1) * 3 = 9, so each offset is 3 along one axis
    offsets = 3.0 * np.eye(4)
    expected = np.vstack([x, x + offsets, x - offsets])
    np.testing.assert_allclose(points(obj, x, P, 4), expected,
                               rtol=1e-10, atol=1e-12)


def test_weighted_points_reproduce_mean_and_covariance():
    obj = JulierSigmaPoints(3, kappa=0.5)
    x = np.array([1.0, -2.0, 0.5])
    P = np.array([[4.0, 1.0, 0.5],
                  [1.0, 3.0, 0.2],
                  [0.5, 0.2, 2.0]])
    got = points(obj, x, P, 3)
    mean = obj.Wm @ got
    diff = got - x
    cov = diff.T @ np.diag(obj.Wc) @ diff
    np.testing.assert_allclose(mean, x, rtol=1e-10)
    np.testing.assert_allclose(cov, P, rtol=1e-10)


def test_number_of_points_matches_num_sigmas():
    obj = JulierSigmaPoints(3, kappa=0.0)
    got = points(obj, np.zeros(3), np.eye(3), 3)
    assert got.shape[0] == obj.num_sigmas() == 7  # 2 * 3 + 1


def test_custom_sqrt_method_is_used():
    def symmetric_sqrt(A):
        values, vectors = np.linalg.eigh(A)
        return vectors @ np.diag(np.sqrt(values)) @ vectors.T

    obj = JulierSigmaPoints(2, kappa=2.0, sqrt_method=symmetric_sqrt)
    x = np.array([10.0, 20.0])
    P = np.array([[5.0, 4.0], [4.0, 5.0]])
    # (2 + 2) P = [[20, 16], [16, 20]]
    # symmetric root = [[4, 2], [2, 4]], since 4*4 + 2*2 = 20 and 2*4*2 = 16
    expected = np.array([
        [10.0, 20.0],
        [14.0, 22.0],  # x + [4, 2]
        [12.0, 24.0],  # x + [2, 4]
        [6.0, 18.0],   # x - [4, 2]
        [8.0, 16.0],   # x - [2, 4]
    ])
    np.testing.assert_allclose(points(obj, x, P, 2), expected, rtol=1e-10)


def test_custom_subtract_for_angles():
    def angle_difference(a, b):
        return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0

    obj = JulierSigmaPoints(1, kappa=2.0, subtract=angle_difference)
    x = np.array([179.0])
    got = points(obj, x, np.array([[4.0]]), 1)
    # sqrt((1 + 2) * 4) = sqrt(12). Compare angular differences from x, so
    # that wrapped and unwrapped representations are both accepted.
    np.testing.assert_allclose(angle_difference(got, x),
                               [[0.0], [R12], [-R12]],
                               rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-12, 1e12], ids=["tiny", "huge"])
def test_change_of_units(scale):
    obj = JulierSigmaPoints(2, kappa=1.0)
    x = np.array([1.0, 2.0]) * scale
    P = np.array([[4.0, 2.0], [2.0, 5.0]]) * scale**2
    # Scaling the units scales x and U by `scale`, so every point scales too
    np.testing.assert_allclose(points(obj, x, P, 2), EXPECTED_2D * scale,
                               rtol=1e-6)


def test_second_call_with_new_mean():
    obj = JulierSigmaPoints(2, kappa=1.0)
    P = np.array([[4.0, 2.0], [2.0, 5.0]])
    points(obj, np.array([1.0, 2.0]), P, 2)
    got = points(obj, np.array([101.0, 202.0]), P, 2)
    # The mean moved by [100, 200], so every point moves by the same amount
    np.testing.assert_allclose(got, EXPECTED_2D + np.array([100.0, 200.0]),
                               rtol=1e-10)


def test_second_call_with_new_covariance():
    obj = JulierSigmaPoints(2, kappa=1.0)
    x = np.array([1.0, 2.0])
    points(obj, x, np.array([[4.0, 2.0], [2.0, 5.0]]), 2)
    got = points(obj, x, np.diag([3.0, 12.0]), 2)
    # 3 * diag(3, 12) = diag(9, 36), so the square root is diag(3, 6)
    expected = np.array([
        [1.0, 2.0],
        [4.0, 2.0],    # 1 + 3
        [1.0, 8.0],    # 2 + 6
        [-2.0, 2.0],   # 1 - 3
        [1.0, -4.0],   # 2 - 6
    ])
    np.testing.assert_allclose(points(obj, x, np.diag([3.0, 12.0]), 2),
                               expected, rtol=1e-10)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


# LOOKS WRONG: "359-1 degreees is 2, not 358", I would expect the signed difference 359 - 1 to be -2, because 359 degrees is equivalent to -1 degrees and 2 is only the magnitude.

# NOT SETTLED: the layout of the returned array is not stated (these tests accept either); is each sigma point a row, shape (2n+1, n), or a column?
# NOT SETTLED: with a custom subtract for angles, should the returned sigma points be wrapped into a particular range, and how is addition defined from subtract alone?
