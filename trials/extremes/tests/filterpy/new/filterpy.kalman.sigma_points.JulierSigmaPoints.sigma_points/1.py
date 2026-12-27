import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import JulierSigmaPoints


def check(got, expected):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_scalar_inputs():
    # n=1, kappa=0: offset = sqrt((1+0)*9) = 3; points 5, 5+3, 5-3
    got = JulierSigmaPoints(1).sigma_points(5, 9)
    check(got, [[5], [8], [2]])


def test_scalar_inputs_with_kappa():
    # n=1, kappa=2: offset = sqrt((1+2)*12) = 6; points 5, 11, -1
    got = JulierSigmaPoints(1, kappa=2).sigma_points(5, 12)
    check(got, [[5], [11], [-1]])


def test_scalar_covariance_is_multiple_of_identity():
    # n=2, kappa=1: sqrt((2+1)*3*I) = 3*I
    got = JulierSigmaPoints(2, kappa=1).sigma_points([5, 7], 3)
    expected = [[5, 7],
                [8, 7],    # [5+3, 7+0]
                [5, 10],   # [5+0, 7+3]
                [2, 7],    # [5-3, 7-0]
                [5, 4]]    # [5-0, 7-3]
    check(got, expected)


def test_correlated_covariance_uses_rows_of_upper_cholesky():
    # n=2, kappa=1: 3P = [[36,18],[18,45]] = U^T U with U = [[6,3],[0,6]]
    P = np.array([[12.0, 6.0], [6.0, 15.0]])
    got = JulierSigmaPoints(2, kappa=1).sigma_points(np.array([10.0, 20.0]), P)
    expected = [[10, 20],
                [16, 23],   # [10+6, 20+3]
                [10, 26],   # [10+0, 20+6]
                [4, 17],    # [10-6, 20-3]
                [10, 14]]   # [10-0, 20-6]
    check(got, expected)


def test_three_dimensions_default_kappa():
    # n=3, kappa=0: 3P = diag(9, 36, 81), square root = diag(3, 6, 9)
    P = np.diag([3.0, 12.0, 27.0])
    got = JulierSigmaPoints(3).sigma_points([10, 20, 30], P)
    expected = [[10, 20, 30],
                [13, 20, 30],   # 10+3
                [10, 26, 30],   # 20+6
                [10, 20, 39],   # 30+9
                [7, 20, 30],    # 10-3
                [10, 14, 30],   # 20-6
                [10, 20, 21]]   # 30-9
    check(got, expected)


def test_negative_kappa():
    # n=2, kappa=-1: (2-1)*P = diag(4, 9), square root = diag(2, 3)
    got = JulierSigmaPoints(2, kappa=-1).sigma_points([10, 20], np.diag([4.0, 9.0]))
    expected = [[10, 20],
                [12, 20],   # 10+2
                [10, 23],   # 20+3
                [8, 20],    # 10-2
                [10, 17]]   # 20-3
    check(got, expected)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(scale):
    # x scales by s and P by s^2, so every point scales by s
    x = np.array([10.0, 20.0]) * scale
    P = np.array([[12.0, 6.0], [6.0, 15.0]]) * scale**2
    got = JulierSigmaPoints(2, kappa=1).sigma_points(x, P)
    # U = [[6,3],[0,6]]*s, as 3P = U^T U
    expected = np.array([[10, 20],
                         [16, 23],   # x + [6,3]
                         [10, 26],   # x + [0,6]
                         [4, 17],    # x - [6,3]
                         [10, 14]])  # x - [0,6]
    check(got, expected * scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_scalar_inputs(scale):
    # offset = sqrt(1*9*s^2) = 3s; points 5s, 8s, 2s
    got = JulierSigmaPoints(1).sigma_points(5 * scale, 9 * scale**2)
    check(got, np.array([[5], [8], [2]]) * scale)


def test_second_call_with_new_covariance_and_mean():
    points = JulierSigmaPoints(1)
    # offset = sqrt(9) = 3
    check(points.sigma_points(5, 9), [[5], [8], [2]])
    # new P: offset = sqrt(16) = 4; points 5, 9, 1
    check(points.sigma_points(5, 16), [[5], [9], [1]])
    # new x: points 20, 20+4, 20-4
    check(points.sigma_points(20, 16), [[20], [24], [16]])


def test_earlier_result_is_not_overwritten_by_second_call():
    points = JulierSigmaPoints(1)
    first = points.sigma_points(5, 9)
    points.sigma_points(100, 400)
    # first call: 5, 5+3, 5-3
    check(first, [[5], [8], [2]])


def test_custom_sqrt_method():
    def symmetric_sqrt(A):
        return np.real(scipy.linalg.sqrtm(A))

    # n=2, kappa=1: 3P = [[5,4],[4,5]], symmetric root = [[2,1],[1,2]]
    P = np.array([[5.0, 4.0], [4.0, 5.0]]) / 3.0
    points = JulierSigmaPoints(2, kappa=1, sqrt_method=symmetric_sqrt)
    expected = [[10, 20],
                [12, 21],   # [10+2, 20+1]
                [11, 22],   # [10+1, 20+2]
                [8, 19],    # [10-2, 20-1]
                [9, 18]]    # [10-1, 20-2]
    check(points.sigma_points([10, 20], P), expected)


def test_custom_subtract_for_angles():
    def subtract_degrees(a, b):
        return np.mod(np.asarray(a) - np.asarray(b), 360.0)

    points = JulierSigmaPoints(1, subtract=subtract_degrees)
    got = np.asarray(points.sigma_points(1.0, 4.0))
    assert got.shape == (3, 1)
    # offset = sqrt(4) = 2; points 1, 1+2 = 3, 1-2 = -1 -> 359 (mod 360)
    np.testing.assert_allclose(np.mod(got, 360.0), [[1], [3], [359]], rtol=1e-9)


# LOOKS WRONG: the example "sigma_points (5, 9, 2)" (and the [5, 2] one) passes kappa to the method, and kappa is listed under its Parameters, but the signature is sigma_points(x, P), so kappa should be given only to the constructor.
# LOOKS WRONG: num_sigmas is described as "Number of sigma points for each variable in the state x", but I would expect the total number of sigma points, 2n+1.
