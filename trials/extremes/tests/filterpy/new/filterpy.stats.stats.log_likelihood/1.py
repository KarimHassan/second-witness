import numpy as np
import pytest

from filterpy.stats.stats import log_likelihood

# The measurement is predicted as Gaussian with mean H x and covariance
# S = H P H' + R, so
# log L = -0.5 * (m*ln(2*pi) + ln(det S) + d' S^-1 d), where d = z - H x.


def _value(result):
    return np.asarray(result).item()


def _check(got, expected):
    np.testing.assert_allclose(_value(got), expected, rtol=1e-6)


def _correlated_inputs():
    z = np.array([2.0, 1.0])
    x = np.array([1.0, 2.0])
    P = np.array([[1.0, 0.5], [0.5, 1.0]])
    H = np.eye(2)
    R = np.eye(2)
    return z, x, P, H, R


# S = [[2, .5], [.5, 2]], det S = 3.75, d = [1, -1]
# d' S^-1 d = (2 + .5 + .5 + 2) / 3.75 = 4/3
CORRELATED_EXPECTED = -0.5 * (2 * np.log(2 * np.pi) + np.log(3.75) + 4.0 / 3.0)


def test_one_dimensional_measurement():
    got = log_likelihood(np.array([3.0]), np.array([1.0]), np.array([[3.0]]),
                         np.array([[1.0]]), np.array([[1.0]]))
    # S = 3 + 1 = 4, d = 3 - 1 = 2, d^2/S = 1
    expected = -0.5 * (np.log(2 * np.pi) + np.log(4.0) + 1.0)
    _check(got, expected)


def test_measurement_matrix_projects_and_scales_state():
    got = log_likelihood(np.array([5.0]), np.array([1.0, 5.0]),
                         np.diag([2.0, 3.0]), np.array([[2.0, 0.0]]),
                         np.array([[1.0]]))
    # H x = 2, S = 2*2*2 + 1 = 9, d = 3, d^2/S = 1
    expected = -0.5 * (np.log(2 * np.pi) + np.log(9.0) + 1.0)
    _check(got, expected)


def test_correlated_two_dimensional_measurement():
    _check(log_likelihood(*_correlated_inputs()), CORRELATED_EXPECTED)


def test_rectangular_measurement_matrix_with_column_vectors():
    z = np.array([[3.0], [8.0]])
    x = np.array([[1.0], [2.0], [3.0]])
    P = np.diag([1.0, 2.0, 3.0])
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    R = np.diag([1.0, 4.0])
    # H x = [1, 5], H P H' = diag(1, 5), S = diag(2, 9), d = [2, 3]
    # quadratic term = 4/2 + 9/9 = 3, det S = 18
    expected = -0.5 * (2 * np.log(2 * np.pi) + np.log(18.0) + 3.0)
    _check(log_likelihood(z, x, P, H, R), expected)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_change_of_units(s):
    z, x, P, H, R = _correlated_inputs()
    got = log_likelihood(z * s, x * s, P * s**2, H, R * s**2)
    # det S scales by s^4 and the quadratic term is unchanged,
    # so log L = base - 0.5*ln(s^4) = base - 2*ln(s)
    expected = CORRELATED_EXPECTED - 2 * np.log(s)
    _check(got, expected)


def test_very_large_magnitude_log_likelihood():
    got = log_likelihood(np.array([1e6]), np.array([0.0]), np.array([[0.5]]),
                         np.array([[1.0]]), np.array([[0.5]]))
    # S = 0.5 + 0.5 = 1, d = 1e6, d^2/S = 1e12
    expected = -0.5 * (np.log(2 * np.pi) + 0.0 + 1e12)
    _check(got, expected)


def test_second_call_with_changed_measurement():
    z, x, P, H, R = _correlated_inputs()
    _check(log_likelihood(z, x, P, H, R), CORRELATED_EXPECTED)
    z_new = np.array([1.0, 2.0])
    # d = [0, 0], det S = 3.75
    expected = -0.5 * (2 * np.log(2 * np.pi) + np.log(3.75))
    _check(log_likelihood(z_new, x, P, H, R), expected)


def test_second_call_with_changed_measurement_noise():
    z, x, P, H, R = _correlated_inputs()
    _check(log_likelihood(z, x, P, H, R), CORRELATED_EXPECTED)
    R_new = 2.0 * np.eye(2)
    # S = [[3, .5], [.5, 3]], det S = 8.75
    # d' S^-1 d = (3 + .5 + .5 + 3) / 8.75 = 7/8.75 = 0.8
    expected = -0.5 * (2 * np.log(2 * np.pi) + np.log(8.75) + 0.8)
    _check(log_likelihood(z, x, P, H, R_new), expected)


# LOOKS WRONG: the documentation says (x, P) is the Gaussian "posterior"; I would expect the prior (predicted) state, because a posterior already conditioned on z would count that measurement twice.
