import numpy as np
import pytest

from filterpy.stats.stats import log_likelihood

# Expected model: x ~ N(x, P) and z = Hx + v with v ~ N(0, R),
# so z ~ N(Hx, S) with S = H P H' + R, and
# log L = -0.5 * (n*ln(2*pi) + ln(det S) + y' S^-1 y), where y = z - Hx.


def value(result):
    return np.asarray(result).item()


def col(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def test_scalar_measurement_at_predicted_mean():
    result = log_likelihood(
        z=col(2), x=col(2), P=np.array([[3.0]]),
        H=np.array([[1.0]]), R=np.array([[1.0]]))
    # Hx = 2, S = 3 + 1 = 4, y = 0
    # -0.5 * (ln(2*pi) + ln(4) + 0)
    expected = -0.5 * (np.log(2 * np.pi) + np.log(4.0))
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_scalar_measurement_away_from_mean():
    result = log_likelihood(
        z=col(5), x=col(2), P=np.array([[3.0]]),
        H=np.array([[1.0]]), R=np.array([[1.0]]))
    # Hx = 2, S = 4, y = 3
    # -0.5 * (ln(2*pi) + ln(4) + 9/4)
    expected = -0.5 * (np.log(2 * np.pi) + np.log(4.0) + 9.0 / 4.0)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_measurement_matrix_scales_mean_and_covariance():
    result = log_likelihood(
        z=col(7), x=col(2), P=np.array([[3.0]]),
        H=np.array([[2.0]]), R=np.array([[4.0]]))
    # Hx = 4, S = 2*3*2 + 4 = 16, y = 3
    # -0.5 * (ln(2*pi) + ln(16) + 9/16)
    expected = -0.5 * (np.log(2 * np.pi) + np.log(16.0) + 9.0 / 16.0)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_two_states_one_measurement_uses_cross_covariance():
    result = log_likelihood(
        z=col(4), x=col(1, 2), P=np.array([[2.0, 0.5], [0.5, 1.0]]),
        H=np.array([[1.0, 1.0]]), R=np.array([[0.5]]))
    # Hx = 1 + 2 = 3, y = 1
    # S = (2 + 0.5 + 0.5 + 1) + 0.5 = 4.5
    # -0.5 * (ln(2*pi) + ln(4.5) + 1/4.5)
    expected = -0.5 * (np.log(2 * np.pi) + np.log(4.5) + 1.0 / 4.5)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_two_dimensional_correlated_measurement():
    result = log_likelihood(
        z=col(2, 1), x=col(1, -1), P=np.array([[1.0, 0.0], [0.0, 2.0]]),
        H=np.eye(2), R=np.array([[1.0, 1.0], [1.0, 2.0]]))
    # S = [[2, 1], [1, 4]], det S = 7, S^-1 = [[4, -1], [-1, 2]] / 7
    # y = [1, 2], y'S^-1 y = (4*1 - 2*1*2 + 2*4) / 7 = 8/7
    # -0.5 * (2*ln(2*pi) + ln(7) + 8/7)
    expected = -0.5 * (2 * np.log(2 * np.pi) + np.log(7.0) + 8.0 / 7.0)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_non_square_measurement_matrix():
    result = log_likelihood(
        z=col(3, 5), x=col(1, 2, 3), P=np.diag([1.0, 2.0, 3.0]),
        H=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        R=np.diag([1.0, 1.0]))
    # Hx = [1, 3], y = [2, 2], S = diag(1+1, 3+1) = diag(2, 4), det = 8
    # y'S^-1 y = 4/2 + 4/4 = 3
    # -0.5 * (2*ln(2*pi) + ln(8) + 3)
    expected = -0.5 * (2 * np.log(2 * np.pi) + np.log(8.0) + 3.0)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_residuals_of_equal_size_are_equally_likely():
    P = np.array([[3.0]])
    H = np.array([[1.0]])
    R = np.array([[1.0]])
    above = log_likelihood(col(5), col(2), P, H, R)
    below = log_likelihood(col(-1), col(2), P, H, R)
    # y = +3 and y = -3 give the same y^2 = 9
    assert value(above) == pytest.approx(value(below), rel=1e-10)


def test_far_measurement_remains_finite_in_log_domain():
    result = log_likelihood(
        z=col(100), x=col(0), P=np.array([[0.5]]),
        H=np.array([[1.0]]), R=np.array([[0.5]]))
    # S = 0.5 + 0.5 = 1, y = 100
    # -0.5 * (ln(2*pi) + ln(1) + 10000), and exp of this underflows to 0
    expected = -0.5 * (np.log(2 * np.pi) + 10000.0)
    assert value(result) == pytest.approx(expected, rel=1e-10)


def test_inputs_are_not_modified():
    z = col(2, 1)
    x = col(1, -1)
    P = np.array([[1.0, 0.0], [0.0, 2.0]])
    H = np.eye(2)
    R = np.array([[1.0, 1.0], [1.0, 2.0]])
    originals = [a.copy() for a in (z, x, P, H, R)]
    log_likelihood(z, x, P, H, R)
    for actual, original in zip((z, x, P, H, R), originals):
        np.testing.assert_array_equal(actual, original)


# LOOKS WRONG: (x, P) is called the "posterior", I would expect the prior (predicted) state, because a posterior already conditioned on z would count z twice in N(z; Hx, HPH' + R).
