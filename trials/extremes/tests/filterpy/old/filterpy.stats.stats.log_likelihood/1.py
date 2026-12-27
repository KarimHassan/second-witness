import numpy as np
import pytest

from filterpy.stats.stats import log_likelihood

# The measurement predicted from a Gaussian state (x, P) is Gaussian with
#   mean = H x,  covariance S = H P H' + R
# so the log-likelihood of z (natural log, k = len(z)) is
#   -0.5 * (k*ln(2*pi) + ln(det S) + y' S^-1 y),  where y = z - H x

LOG_2PI = np.log(2 * np.pi)


def test_scalar_measurement_identity_h():
    z = np.array([4.0])
    x = np.array([2.0])
    P = np.array([[3.0]])
    H = np.array([[1.0]])
    R = np.array([[1.0]])
    # Hx = 2, S = 3 + 1 = 4, y = 4 - 2 = 2, y'S^-1y = 4/4 = 1
    expected = -0.5 * (LOG_2PI + np.log(4.0) + 1.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_h_scales_both_mean_and_covariance():
    z = np.array([2.0])
    x = np.array([1.5])
    P = np.array([[0.5]])
    H = np.array([[2.0]])
    R = np.array([[0.25]])
    # Hx = 3, S = 2*0.5*2 + 0.25 = 2.25, y = 2 - 3 = -1, quad = 1/2.25
    expected = -0.5 * (LOG_2PI + np.log(2.25) + 1.0 / 2.25)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_partial_observation_of_state():
    z = np.array([3.0])
    x = np.array([1.0, 2.0])
    P = np.array([[4.0, 1.0], [1.0, 9.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    # Hx = 1, S = 4 + 1 = 5, y = 2, quad = 4/5
    expected = -0.5 * (LOG_2PI + np.log(5.0) + 4.0 / 5.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_column_vector_inputs():
    z = np.array([[3.0]])
    x = np.array([[1.0], [2.0]])
    P = np.array([[4.0, 1.0], [1.0, 9.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    # Hx = 1, S = 4 + 1 = 5, y = 2, quad = 4/5
    expected = -0.5 * (LOG_2PI + np.log(5.0) + 4.0 / 5.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_two_dimensional_correlated_covariance():
    z = np.array([2.0, 1.0])
    x = np.array([1.0, -1.0])
    P = np.array([[2.0, 1.0], [1.0, 2.0]])
    H = np.eye(2)
    R = np.eye(2)
    # S = [[3, 1], [1, 3]], det = 8, S^-1 = [[3, -1], [-1, 3]] / 8
    # y = [1, 2], quad = (3*1 - 2*1*2 + 3*4) / 8 = 11/8
    expected = -0.5 * (2 * LOG_2PI + np.log(8.0) + 11.0 / 8.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_rectangular_measurement_matrix():
    z = np.array([5.0, 2.0])
    x = np.array([1.0, 2.0, 3.0])
    P = np.diag([1.0, 2.0, 3.0])
    H = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    R = np.diag([1.0, 4.0])
    # Hx = [3, 6], HPH' = diag(1+2, 4*3) = diag(3, 12), S = diag(4, 16)
    # y = [2, -4], quad = 4/4 + 16/16 = 2, det = 64
    expected = -0.5 * (2 * LOG_2PI + np.log(64.0) + 2.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_measurement_at_predicted_mean():
    z = np.array([1.0, 2.0])
    x = np.array([1.0, 2.0])
    P = np.eye(2)
    H = np.eye(2)
    R = np.eye(2)
    # y = 0, S = 2I, det = 4
    expected = -0.5 * (2 * LOG_2PI + np.log(4.0))
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_distant_measurement_stays_finite_and_accurate():
    z = np.array([100.0])
    x = np.array([0.0])
    P = np.array([[0.5]])
    H = np.array([[1.0]])
    R = np.array([[0.5]])
    # S = 1, y = 100, quad = 10000; the density itself underflows to 0
    expected = -0.5 * (LOG_2PI + 0.0 + 10000.0)
    assert log_likelihood(z, x, P, H, R) == pytest.approx(expected, rel=1e-12)


def test_symmetric_about_predicted_measurement():
    x = np.array([2.0])
    P = np.array([[1.0]])
    H = np.array([[3.0]])
    R = np.array([[2.0]])
    # Hx = 6, so z = 4 and z = 8 both have |y| = 2; S = 9 + 2 = 11
    expected = -0.5 * (LOG_2PI + np.log(11.0) + 4.0 / 11.0)
    for z in (4.0, 8.0):
        result = log_likelihood(np.array([z]), x, P, H, R)
        assert result == pytest.approx(expected, rel=1e-12)


# LOOKS WRONG: (x, P) is called the "posterior", I would expect the prior (predicted) state for a Kalman measurement likelihood, because a posterior already updated with z would count z twice.
