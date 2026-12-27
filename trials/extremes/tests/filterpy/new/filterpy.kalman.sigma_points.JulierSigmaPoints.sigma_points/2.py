import numpy as np
import pytest
import scipy.linalg

from filterpy.kalman.sigma_points import JulierSigmaPoints


def check(got, expected, rtol=1e-9):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=rtol)


def test_scalar_inputs():
    sp = JulierSigmaPoints(n=1, kappa=2.0)
    # d = sqrt((1+2)*9) = sqrt(27)
    d = np.sqrt(27.0)
    # [x, x+d, x-d] = [5, 5+d, 5-d]
    check(sp.sigma_points(5, 9), [[5.0], [5.0 + d], [5.0 - d]])


def test_default_kappa_is_zero():
    sp = JulierSigmaPoints(n=2)
    # (n+kappa)P = 2*diag(8, 18) = diag(16, 36); offsets 4 and 6
    got = sp.sigma_points([1.0, 2.0], np.diag([8.0, 18.0]))
    # rows: x, x+[4,0], x+[0,6], x-[4,0], x-[0,6]
    check(got, [[1, 2], [5, 2], [1, 8], [-3, 2], [1, -4]])


def test_scalar_P_means_identity_times_P():
    sp = JulierSigmaPoints(n=2, kappa=2.0)
    # (2+2)*9 = 36; offset sqrt(36) = 6
    got = sp.sigma_points(np.array([5.0, 2.0]), 9.0)
    check(got, [[5, 2], [11, 2], [5, 8], [-1, 2], [5, -4]])


def test_integer_inputs_not_truncated():
    sp = JulierSigmaPoints(n=2, kappa=0.0)
    got = sp.sigma_points([1, 2], np.array([[1, 0], [0, 1]]))
    # offset sqrt(2*1) = sqrt(2)
    r = np.sqrt(2.0)
    check(got, [[1, 2], [1 + r, 2], [1, 2 + r], [1 - r, 2], [1, 2 - r]])


def test_correlated_covariance_uses_upper_cholesky():
    sp = JulierSigmaPoints(n=2, kappa=1.0)
    x = np.array([10.0, 20.0])
    P = np.array([[4.0, 2.0], [2.0, 3.0]])
    # 3P = [[12, 6], [6, 9]] = U'U
    # U00 = sqrt(12); U01 = 6/sqrt(12) = sqrt(3); U11 = sqrt(9-3) = sqrt(6)
    a, b, c = np.sqrt(12.0), np.sqrt(3.0), np.sqrt(6.0)
    expected = [[10, 20],
                [10 + a, 20 + b],
                [10, 20 + c],
                [10 - a, 20 - b],
                [10, 20 - c]]
    check(sp.sigma_points(x, P), expected)


@pytest.mark.parametrize("sqrt_method", [None, scipy.linalg.sqrtm])
def test_sigma_points_reproduce_covariance(sqrt_method):
    n, kappa = 3, 0.5
    sp = JulierSigmaPoints(n=n, kappa=kappa, sqrt_method=sqrt_method)
    x = np.array([1.0, -2.0, 3.0])
    P = np.array([[4.0, 1.0, 0.5],
                  [1.0, 3.0, 0.2],
                  [0.5, 0.2, 2.0]])
    got = np.asarray(sp.sigma_points(x, P))
    assert got.shape == (7, 3)  # (2n+1, n)
    check(got[0], x)
    # plus and minus points are symmetric: (chi[k] + chi[n+k]) / 2 = x
    check((got[1:4] + got[4:]) / 2, np.tile(x, (3, 1)))
    # sum of d d' over 2n points = 2 * (n+kappa) * P = 7P
    d = got[1:] - x
    check(d.T @ d, 7.0 * P)


def test_custom_sqrt_method_is_used():
    def diag_sqrt(A):
        return np.diag(np.sqrt(np.diag(A)))

    sp = JulierSigmaPoints(n=2, kappa=2.0, sqrt_method=diag_sqrt)
    # 4P has diagonal [16, 36]; the helper gives offsets 4 and 6
    got = sp.sigma_points([0.0, 0.0], np.array([[4.0, 1.0], [1.0, 9.0]]))
    check(got, [[0, 0], [4, 0], [0, 6], [-4, 0], [0, -6]])


def test_custom_subtract_wraps_angles():
    def subtract(a, b):
        return np.mod(np.subtract(a, b), 360.0)

    sp = JulierSigmaPoints(n=1, kappa=0.0, subtract=subtract)
    # offset sqrt(1*100) = 10; 359+10 = 369 -> 9; 359-10 = 349
    check(sp.sigma_points(359.0, 100.0), [[359.0], [9.0], [349.0]])


def test_very_small_values():
    sp = JulierSigmaPoints(n=2, kappa=1.0)
    got = sp.sigma_points([1e-12, 2e-12], np.diag([4e-24, 9e-24]))
    # offsets sqrt(3*4e-24) = sqrt(12)e-12, sqrt(3*9e-24) = sqrt(27)e-12
    a, b = np.sqrt(12.0), np.sqrt(27.0)
    expected = np.array([[1, 2],
                         [1 + a, 2],
                         [1, 2 + b],
                         [1 - a, 2],
                         [1, 2 - b]]) * 1e-12
    check(got, expected, rtol=1e-6)


def test_very_large_values():
    sp = JulierSigmaPoints(n=2, kappa=1.0)
    got = sp.sigma_points([1e12, 2e12], np.diag([4e24, 9e24]))
    # offsets sqrt(3*4e24) = sqrt(12)e12, sqrt(3*9e24) = sqrt(27)e12
    a, b = np.sqrt(12.0), np.sqrt(27.0)
    expected = np.array([[1, 2],
                         [1 + a, 2],
                         [1, 2 + b],
                         [1 - a, 2],
                         [1, 2 - b]]) * 1e12
    check(got, expected, rtol=1e-6)


def test_second_call_with_new_P_and_x():
    sp = JulierSigmaPoints(n=1, kappa=2.0)
    # offset sqrt(3*3) = 3
    check(sp.sigma_points(1.0, 3.0), [[1], [4], [-2]])
    # new P: offset sqrt(3*12) = 6
    check(sp.sigma_points(1.0, 12.0), [[1], [7], [-5]])
    # new x: 10, 10+6, 10-6
    check(sp.sigma_points(10.0, 12.0), [[10], [16], [4]])


def test_earlier_result_not_changed_by_second_call():
    sp = JulierSigmaPoints(n=1, kappa=0.0)
    # offset sqrt(1*4) = 2
    first = sp.sigma_points(0.0, 4.0)
    # offset sqrt(1*25) = 5
    second = sp.sigma_points(1.0, 25.0)
    check(first, [[0], [2], [-2]])
    check(second, [[1], [6], [-4]])


# LOOKS WRONG: the examples "sigma_points(5, 9, 2)" and "sigma_points([5, 2], 9*eye(2), 2)", and the listed "kappa" parameter, pass kappa to the method, but its signature is sigma_points(self, x, P), so kappa should be given only to the constructor.
