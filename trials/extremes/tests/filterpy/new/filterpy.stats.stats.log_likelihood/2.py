import numpy as np
import pytest

from filterpy.stats.stats import log_likelihood

# The documented quantity is the natural log of the density of z under the
# measurement distribution implied by the Gaussian state (x, P):
#   z ~ N(H x, S),  S = H P H' + R
#   ll = -0.5 * (m ln(2 pi) + ln det(S) + r' S^-1 r),  r = z - H x


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def col(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def mat(rows):
    return np.array(rows, dtype=float)


def test_scalar_measurement():
    got = log_likelihood(col(3), col(2), mat([[4]]), mat([[1]]), mat([[1]]))
    # r = 3 - 2 = 1; S = 4 + 1 = 5
    # -0.5 * (ln(2 pi 5) + 1/5) = -1.8236574894
    check(got, -0.5 * (np.log(2 * np.pi * 5) + 1 / 5))


def test_measurement_equal_to_prediction():
    got = log_likelihood(col(2), col(2), mat([[4]]), mat([[1]]), mat([[1]]))
    # r = 0; S = 5; -0.5 * ln(2 pi 5) = -1.7236574894
    check(got, -0.5 * np.log(2 * np.pi * 5))


def test_non_unit_measurement_matrix():
    got = log_likelihood(col(7), col(2), mat([[4]]), mat([[3]]), mat([[13]]))
    # Hx = 6; r = 1; S = 3*4*3 + 13 = 49
    # -0.5 * (ln(2 pi 49) + 1/49)
    check(got, -0.5 * (np.log(2 * np.pi * 49) + 1 / 49))


def test_partial_observation_of_state():
    x = col(1, 2)
    P = mat([[2, 0.5], [0.5, 1]])
    got = log_likelihood(col(2.5), x, P, mat([[1, 0]]), mat([[0.5]]))
    # Hx = 1; r = 1.5; S = 2 + 0.5 = 2.5; q = 2.25 / 2.5 = 0.9
    check(got, -0.5 * (np.log(2 * np.pi * 2.5) + 0.9))


def test_measurement_uses_state_cross_covariance():
    x = col(1, 2)
    P = mat([[2, 0.5], [0.5, 1]])
    got = log_likelihood(col(1), x, P, mat([[1, 1]]), mat([[1]]))
    # Hx = 3; r = -2; S = (2 + 0.5 + 0.5 + 1) + 1 = 5; q = 4/5
    check(got, -0.5 * (np.log(2 * np.pi * 5) + 0.8))


def test_two_dimensional_correlated_measurement():
    got = log_likelihood(col(1, 2), col(0, 0), mat([[2, 1], [1, 2]]),
                         np.eye(2), np.eye(2))
    # S = [[3, 1], [1, 3]]; det = 8; S^-1 = [[3, -1], [-1, 3]] / 8
    # r = [1, 2]; q = (3 - 2 - 2 + 12) / 8 = 11/8
    check(got, -0.5 * (2 * np.log(2 * np.pi) + np.log(8) + 11 / 8))


def test_more_measurements_than_states():
    H = mat([[1, 0], [0, 1], [1, 1]])
    got = log_likelihood(col(2, 1, 3), col(1, 2), np.eye(2), H, np.eye(3))
    # Hx = [1, 2, 3]; r = [1, -1, 0]
    # S = [[2, 0, 1], [0, 2, 1], [1, 1, 3]]; det = 2*5 + 1*(-2) = 8
    # S r = 2 r, so q = r'r / 2 = 1
    check(got, -0.5 * (3 * np.log(2 * np.pi) + np.log(8) + 1))


@pytest.mark.parametrize("exponent", [-12, 12])
def test_state_and_measurement_in_other_units(exponent):
    s = 10.0 ** exponent
    got = log_likelihood(col(1, 2) * s, col(0, 0),
                         mat([[2, 1], [1, 2]]) * s**2,
                         np.eye(2), np.eye(2) * s**2)
    # det(S) = 8 s^4; q is unchanged at 11/8
    # ll = -0.5 * (2 ln(2 pi) + ln 8 + 11/8) - 2 * exponent * ln 10
    expected = (-0.5 * (2 * np.log(2 * np.pi) + np.log(8) + 11 / 8)
                - 2 * exponent * np.log(10))
    check(got, expected)


@pytest.mark.parametrize("exponent", [-12, 12])
def test_measurement_alone_in_other_units(exponent):
    s = 10.0 ** exponent
    got = log_likelihood(col(3) * s, col(2), mat([[4]]),
                         mat([[1]]) * s, mat([[1]]) * s**2)
    # r = s; S = 5 s^2; q = 1/5
    # ll = -0.5 * (ln(2 pi 5) + 1/5) - exponent * ln 10
    expected = -0.5 * (np.log(2 * np.pi * 5) + 0.2) - exponent * np.log(10)
    check(got, expected)


def test_extremely_unlikely_measurement():
    got = log_likelihood(col(1e12), col(0), mat([[1]]), mat([[1]]),
                         mat([[1]]))
    # r = 1e12; S = 2; q = 1e24 / 2 = 5e23
    # -0.5 * (ln(4 pi) + 5e23), about -2.5e23
    check(got, -0.5 * (np.log(4 * np.pi) + 5e23))


def test_second_call_with_changed_measurement():
    z, x = col(3), col(2)
    P, H, R = mat([[4]]), mat([[1]]), mat([[1]])
    first = log_likelihood(z, x, P, H, R)
    z[0, 0] = 7
    second = log_likelihood(z, x, P, H, R)
    # first: r = 1, S = 5; second: r = 5, S = 5, q = 25/5 = 5
    check(first, -0.5 * (np.log(2 * np.pi * 5) + 0.2))
    check(second, -0.5 * (np.log(2 * np.pi * 5) + 5))


def test_second_call_with_changed_measurement_noise():
    z, x = col(3), col(2)
    P, H, R = mat([[4]]), mat([[1]]), mat([[1]])
    log_likelihood(z, x, P, H, R)
    R[0, 0] = 6
    got = log_likelihood(z, x, P, H, R)
    # r = 1; S = 4 + 6 = 10
    check(got, -0.5 * (np.log(2 * np.pi * 10) + 0.1))


def test_second_call_with_changed_state_covariance():
    z, x = col(3), col(2)
    P, H, R = mat([[4]]), mat([[1]]), mat([[1]])
    log_likelihood(z, x, P, H, R)
    P[0, 0] = 9
    got = log_likelihood(z, x, P, H, R)
    # r = 1; S = 9 + 1 = 10
    check(got, -0.5 * (np.log(2 * np.pi * 10) + 0.1))


def test_second_call_with_changed_state_and_measurement_matrix():
    z, x = col(7), col(2)
    P, H, R = mat([[4]]), mat([[1]]), mat([[13]])
    log_likelihood(z, x, P, H, R)
    H[0, 0] = 3
    got = log_likelihood(z, x, P, H, R)
    # r = 7 - 6 = 1; S = 36 + 13 = 49
    check(got, -0.5 * (np.log(2 * np.pi * 49) + 1 / 49))
    x[0, 0] = 0
    got = log_likelihood(z, x, P, H, R)
    # r = 7; S = 49; q = 49/49 = 1
    check(got, -0.5 * (np.log(2 * np.pi * 49) + 1))


# LOOKS WRONG: (x, P) is called the "posterior", I would expect the prior (predicted) state, because a posterior already conditioned on z would count that measurement twice in its likelihood.
