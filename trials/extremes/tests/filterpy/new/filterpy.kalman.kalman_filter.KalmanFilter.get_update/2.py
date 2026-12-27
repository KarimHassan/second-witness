import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter(x, P, H, R):
    x = np.array(x, dtype=float)
    H = np.array(H, dtype=float)
    f = KalmanFilter(dim_x=x.shape[0], dim_z=H.shape[0])
    f.x = x
    f.P = np.array(P, dtype=float)
    f.H = H
    f.R = np.array(R, dtype=float)
    return f


def check(result, x_expected, P_expected):
    x, P = result
    x_expected = np.array(x_expected, dtype=float)
    P_expected = np.array(P_expected, dtype=float)
    assert np.size(x) == x_expected.size
    assert np.shape(P) == P_expected.shape
    np.testing.assert_allclose(np.ravel(x), x_expected.ravel(), rtol=1e-6)
    np.testing.assert_allclose(P, P_expected, rtol=1e-6)


def scalar_filter():
    return make_filter([[2.0]], [[4.0]], [[1.0]], [[1.0]])


def test_scalar_state_and_measurement():
    f = scalar_filter()
    # y = 7 - 2 = 5; S = 4 + 1 = 5; K = 4/5 = 0.8
    # x = 2 + 0.8*5 = 6; P = (1 - 0.8)*4 = 0.8
    check(f.get_update(7.0), [[6.0]], [[0.8]])


def test_column_measurement():
    f = scalar_filter()
    # same arithmetic as the scalar case: x = 6, P = 0.8
    check(f.get_update(np.array([[7.0]])), [[6.0]], [[0.8]])


def test_non_unit_measurement_function():
    f = make_filter([[1.0]], [[3.0]], [[2.0]], [[4.0]])
    # y = 10 - 2*1 = 8; S = 2*3*2 + 4 = 16; K = 3*2/16 = 0.375
    # x = 1 + 0.375*8 = 4; P = (1 - 0.375*2)*3 = 0.75
    check(f.get_update(10.0), [[4.0]], [[0.75]])


def test_unobserved_state_updated_through_covariance():
    f = make_filter([[2.0], [1.0]], [[4.0, 2.0], [2.0, 3.0]],
                    [[1.0, 0.0]], [[1.0]])
    # y = 7 - 2 = 5; S = 4 + 1 = 5; K = [4, 2]/5 = [0.8, 0.4]
    # x = [2 + 0.8*5, 1 + 0.4*5] = [6, 3]
    # P = P - K S K' = [[4-3.2, 2-1.6], [2-1.6, 3-0.8]]
    check(f.get_update(7.0), [[6.0], [3.0]], [[0.8, 0.4], [0.4, 2.2]])


def test_two_dimensional_measurement():
    f = make_filter([[1.0], [2.0]], [[4.0, 0.0], [0.0, 9.0]],
                    [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 3.0]])
    # S = diag(4+1, 9+3) = diag(5, 12); K = diag(4/5, 9/12)
    # x = [1 + 0.8*(6-1), 2 + 0.75*(6-2)] = [5, 5]
    # P = diag((1-0.8)*4, (1-0.75)*9) = diag(0.8, 2.25)
    check(f.get_update(np.array([[6.0], [6.0]])),
          [[5.0], [5.0]], [[0.8, 0.0], [0.0, 2.25]])


def test_one_dimensional_state_vector():
    f = make_filter([2.0, 1.0], [[4.0, 2.0], [2.0, 3.0]],
                    [[1.0, 0.0]], [[1.0]])
    # K = [0.8, 0.4]; y = 5; x = [6, 3]; P as in the column-state case
    check(f.get_update(7.0), [6.0, 3.0], [[0.8, 0.4], [0.4, 2.2]])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_change_of_units(s):
    f = make_filter([[2.0 * s], [1.0 * s]],
                    [[4.0 * s**2, 2.0 * s**2], [2.0 * s**2, 3.0 * s**2]],
                    [[1.0, 0.0]], [[1.0 * s**2]])
    # S = 5 s^2; K = [0.8, 0.4]; y = 5 s
    # x = [6 s, 3 s]; P = [[0.8, 0.4], [0.4, 2.2]] s^2
    check(f.get_update(7.0 * s),
          [[6.0 * s], [3.0 * s]],
          [[0.8 * s**2, 0.4 * s**2], [0.4 * s**2, 2.2 * s**2]])


def test_does_not_alter_filter_state():
    f = make_filter([[2.0], [1.0]], [[4.0, 2.0], [2.0, 3.0]],
                    [[1.0, 0.0]], [[1.0]])
    x_before = f.x.copy()
    P_before = f.P.copy()
    f.get_update(7.0)
    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.P, P_before)


def test_second_call_with_new_measurement():
    f = scalar_filter()
    f.get_update(7.0)
    # y = 12 - 2 = 10; K = 0.8; x = 2 + 8 = 10; P = 0.8
    check(f.get_update(12.0), [[10.0]], [[0.8]])


def test_second_call_after_changing_R():
    f = scalar_filter()
    f.get_update(7.0)
    f.R = np.array([[4.0]])
    # S = 4 + 4 = 8; K = 0.5; x = 2 + 0.5*5 = 4.5; P = 0.5*4 = 2
    check(f.get_update(7.0), [[4.5]], [[2.0]])


def test_second_call_after_changing_H():
    f = scalar_filter()
    f.get_update(7.0)
    f.H = np.array([[2.0]])
    # y = 7 - 4 = 3; S = 16 + 1 = 17; K = 8/17
    # x = 2 + 24/17 = 58/17; P = (1 - 16/17)*4 = 4/17
    check(f.get_update(7.0), [[58.0 / 17.0]], [[4.0 / 17.0]])


def test_second_call_after_changing_x_and_P():
    f = scalar_filter()
    f.get_update(7.0)
    f.x = np.array([[3.0]])
    f.P = np.array([[1.0]])
    # y = 7 - 3 = 4; S = 2; K = 0.5; x = 3 + 2 = 5; P = 0.5
    check(f.get_update(7.0), [[5.0]], [[0.5]])


# LOOKS WRONG: the example says `f.R = 5` is allowed and then "this must be a 2 dimensional array"; I would expect one rule, since a scalar is not a 2-D array.
# LOOKS WRONG: `compute_log_likelihood : bool (default = True)` is listed as a constructor parameter; I would expect it to be absent or in the signature, since `__init__(self, dim_x, dim_z)` does not accept it.
# NOT SETTLED: the shape of the returned state when `x` is 1-D or `z` is a scalar or column: should it always match the shape of `self.x`?
