import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def gaussian_ll_1d(y, S):
    # log N(y; 0, S) = -0.5 * (log(2*pi) + log(S) + y^2 / S)
    return -0.5 * (np.log(2 * np.pi) + np.log(S) + y**2 / S)


def test_documented_univariate_example():
    # y = 1 - 1*1 = 0; S = 1*2*1 + 1 = 3; K = 2/3
    # x = 1 + K*0 = 1; P = (1 - 2/3)*2 = 2/3
    x, P = update(1.0, 2.0, 1.0, 1.0, 1.0)
    check(x, 1.0)
    check(P, 2.0 / 3.0)
    assert np.ndim(x) == 0
    assert np.ndim(P) == 0


def test_univariate_default_H():
    # y = 14 - 10 = 4; S = 3 + 1 = 4; K = 3/4
    # x = 10 + 0.75*4 = 13; P = (1 - 0.75)*3 = 0.75
    x, P = update(10.0, 3.0, 14.0, 1.0)
    check(x, 13.0)
    check(P, 0.75)


def test_univariate_return_all():
    # y = 10 - 2*3 = 4; S = 2*4*2 + 9 = 25; K = 4*2/25 = 0.32
    # x = 3 + 0.32*4 = 4.28; P = (1 - 0.32*2)*4 = 1.44
    result = update(3.0, 4.0, 10.0, 9.0, H=2.0, return_all=True)
    assert len(result) == 6
    x, P, y, K, S, ll = result
    check(x, 4.28)
    check(P, 1.44)
    check(y, 4.0)
    check(K, 0.32)
    check(S, 25.0)
    check(ll, gaussian_ll_1d(4.0, 25.0))


def test_none_measurement_changes_nothing_scalar():
    x, P = update(3.0, 4.0, None, 9.0, H=2.0)
    check(x, 3.0)
    check(P, 4.0)


def test_none_measurement_changes_nothing_array():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]])
    x, P = update(x0.copy(), P0.copy(), None, np.array([[1.0]]),
                  H=np.array([[1.0, 0.0]]))
    check(x, x0)
    check(P, P0)


def test_two_states_one_measurement_scalar_z():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    x, P, y, K, S, ll = update(x0, P0, 5.0, R, H=H, return_all=True)
    # y = 5 - 1 = 4; S = 4 + 1 = 5; K = [4, 2]/5 = [0.8, 0.4]
    check(y, [[4.0]])
    check(S, [[5.0]])
    check(K, [[0.8], [0.4]])
    # x = [1 + 0.8*4, 2 + 0.4*4] = [4.2, 3.6]
    check(x, [[4.2], [3.6]])
    # P - K*S*K' = [[4-3.2, 2-1.6], [2-1.6, 3-0.8]]
    check(P, [[0.8, 0.4], [0.4, 2.2]])
    # -0.5*(log(2*pi) + log(5) + 16/5)
    check(ll, gaussian_ll_1d(4.0, 5.0))


def test_measurement_of_sum_of_states():
    x0 = np.array([[1.0], [1.0]])
    P0 = np.array([[2.0, 0.0], [0.0, 3.0]])
    H = np.array([[1.0, 1.0]])
    x, P = update(x0, P0, 12.0, 5.0, H=H)
    # y = 12 - 2 = 10; S = 2 + 3 + 5 = 10; K = [0.2, 0.3]
    # x = [1 + 2, 1 + 3]
    check(x, [[3.0], [4.0]])
    # [[2 - 0.2*2, -0.2*3], [-0.3*2, 3 - 0.3*3]]
    check(P, [[1.6, -0.6], [-0.6, 2.1]])


@pytest.mark.parametrize("z", [
    [6.0, 10.0],
    np.array([6.0, 10.0]),
    np.array([[6.0], [10.0]]),
])
def test_two_measurements_z_convertible_to_column(z):
    x0 = np.array([[1.0], [2.0]])
    P0 = np.diag([4.0, 9.0])
    R = np.diag([1.0, 3.0])
    x, P, y, K, S, ll = update(x0, P0, z, R, H=np.eye(2), return_all=True)
    # y = [6-1, 10-2] = [5, 8]; S = diag(4+1, 9+3)
    check(y, [[5.0], [8.0]])
    check(S, np.diag([5.0, 12.0]))
    # K = diag(4/5, 9/12)
    check(K, np.diag([0.8, 0.75]))
    # x = [1 + 0.8*5, 2 + 0.75*8] = [5, 8]
    check(x, [[5.0], [8.0]])
    # P = diag(0.2*4, 0.25*9)
    check(P, np.diag([0.8, 2.25]))
    # -0.5*(2*log(2*pi) + log(5*12) + 25/5 + 64/12)
    check(ll, -0.5 * (2 * np.log(2 * np.pi) + np.log(60.0)
                      + 25.0 / 5.0 + 64.0 / 12.0))


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_univariate_extreme_units(s):
    x, P, y, K, S, ll = update(1.0 * s, 2.0 * s**2, 3.0 * s, 1.0 * s**2,
                               H=1.0, return_all=True)
    # y = (3-1)s = 2s; S = (2+1)s^2 = 3s^2; K = 2/3
    check(y, 2.0 * s)
    check(S, 3.0 * s**2)
    check(K, 2.0 / 3.0)
    # x = s + (2/3)*2s = (7/3)s; P = (1/3)*2s^2 = (2/3)s^2
    check(x, 7.0 / 3.0 * s)
    check(P, 2.0 / 3.0 * s**2)
    check(ll, gaussian_ll_1d(2.0 * s, 3.0 * s**2))


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_multivariate_extreme_units(s):
    x0 = np.array([[1.0], [2.0]]) * s
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]]) * s**2
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]]) * s**2
    x, P = update(x0, P0, 5.0 * s, R, H=H)
    # same as the unit case: x scales by s, P by s^2
    check(x, np.array([[4.2], [3.6]]) * s)
    check(P, np.array([[0.8, 0.4], [0.4, 2.2]]) * s**2)


def test_second_call_with_changed_R():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 2.0], [2.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    update(x0, P0, 5.0, R, H=H)
    R[0, 0] = 6.0
    x, P = update(x0, P0, 5.0, R, H=H)
    # y = 4; S = 4 + 6 = 10; K = [0.4, 0.2]
    # x = [1 + 1.6, 2 + 0.8]
    check(x, [[2.6], [2.8]])
    # [[4 - 1.6, 2 - 0.8], [2 - 0.8, 3 - 0.4]]
    check(P, [[2.4, 1.2], [1.2, 2.6]])


def test_second_call_with_changed_H():
    update(3.0, 4.0, 10.0, 9.0, H=2.0)
    x, P = update(3.0, 4.0, 10.0, 9.0, H=1.0)
    # y = 10 - 3 = 7; S = 4 + 9 = 13; K = 4/13
    # x = 3 + 28/13 = 67/13; P = (9/13)*4 = 36/13
    check(x, 67.0 / 13.0)
    check(P, 36.0 / 13.0)


# LOOKS WRONG: H is documented as shape (dim_x, dim_x), I would expect (dim_z, dim_x), because H maps the state into measurement space and z, R have dimension dim_z.
# LOOKS WRONG: the example "update(x, P, 1" is cut off, I would expect a complete call with z, R and H, because as written it is not valid usage.

# NOT SETTLED: when H is omitted and dim_x > 1, does "a value of 1" mean the identity, a row of ones, or something else, and what should happen if dim_z differs from dim_x?
# NOT SETTLED: when z is None and return_all=True, what should be returned for y, K, S and log_likelihood?
