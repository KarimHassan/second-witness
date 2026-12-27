import numpy as np
import pytest

from filterpy.hinfinity.hinfinity_filter import HInfinityFilter


def make_filter(x, F, B=None):
    f = HInfinityFilter(dim_x=2, dim_z=1, gamma=0.1)
    f.x = np.array(x, dtype=float)
    f.F = np.array(F, dtype=float)
    if B is not None:
        f.B = np.array(B, dtype=float)
    return f


def check(got, expected):
    expected = np.array(expected, dtype=float)
    assert np.shape(got) == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6)


F = [[1.0, 0.5], [0.0, 1.0]]
X = [[2.0], [4.0]]
B = [[3.0], [5.0]]


def test_prediction_without_control():
    f = make_filter(X, F, B)
    # [1*2 + 0.5*4, 0*2 + 1*4] = [4, 4]
    check(f.get_prediction(), [[4.0], [4.0]])


def test_prediction_with_control():
    f = make_filter(X, F, B)
    u = np.array([[2.0]])
    # F x = [4, 4]; B u = [3*2, 5*2] = [6, 10]; sum = [10, 14]
    check(f.get_prediction(u), [[10.0], [14.0]])


def test_prediction_with_negative_control():
    f = make_filter(X, F, B)
    u = np.array([[-3.0]])
    # F x = [4, 4]; B u = [-9, -15]; sum = [-5, -11]
    check(f.get_prediction(u=u), [[-5.0], [-11.0]])


def test_omitted_control_with_two_control_inputs():
    f = make_filter(X, F, [[1.0, 2.0], [3.0, 4.0]])
    # no control: F x = [4, 4], still a single state vector
    check(f.get_prediction(), [[4.0], [4.0]])


def test_two_control_inputs():
    f = make_filter(X, F, [[1.0, 2.0], [3.0, 4.0]])
    u = np.array([[1.0], [10.0]])
    # B u = [1*1 + 2*10, 3*1 + 4*10] = [21, 43]; plus F x [4, 4] = [25, 47]
    check(f.get_prediction(u), [[25.0], [47.0]])


def test_very_small_values():
    f = make_filter([[2e-12], [4e-12]], F, B)
    u = np.array([[2e-12]])
    # F x = [4e-12, 4e-12]; B u = [6e-12, 10e-12]; sum = [10e-12, 14e-12]
    check(f.get_prediction(u), [[1.0e-11], [1.4e-11]])


def test_very_large_values():
    f = make_filter([[2e12], [4e12]], F, B)
    u = np.array([[2e12]])
    # F x = [4e12, 4e12]; B u = [6e12, 10e12]; sum = [10e12, 14e12]
    check(f.get_prediction(u), [[1.0e13], [1.4e13]])


def test_does_not_alter_filter_state():
    f = make_filter(X, F, B)
    P_before = np.array(f.P, copy=True)
    Q_before = np.array(f.Q, copy=True)

    f.get_prediction(np.array([[2.0]]))

    np.testing.assert_array_equal(f.x, np.array(X))
    np.testing.assert_array_equal(f.F, np.array(F))
    np.testing.assert_array_equal(f.B, np.array(B))
    np.testing.assert_array_equal(f.P, P_before)
    np.testing.assert_array_equal(f.Q, Q_before)


def test_repeated_call_does_not_advance_state():
    f = make_filter(X, F, B)
    first = np.array(f.get_prediction(), copy=True)
    second = f.get_prediction()
    # both are F x = [4, 4]
    check(first, [[4.0], [4.0]])
    check(second, [[4.0], [4.0]])


def test_second_call_with_new_control():
    f = make_filter(X, F, B)
    f.get_prediction(np.array([[2.0]]))
    # F x = [4, 4]; B*4 = [12, 20]; sum = [16, 24]
    check(f.get_prediction(np.array([[4.0]])), [[16.0], [24.0]])


def test_second_call_after_changing_state():
    f = make_filter(X, F, B)
    f.get_prediction()
    f.x = np.array([[10.0], [20.0]])
    # [10 + 0.5*20, 20] = [20, 20]
    check(f.get_prediction(), [[20.0], [20.0]])


def test_second_call_after_changing_transition_matrix():
    f = make_filter(X, F, B)
    f.get_prediction()
    f.F = np.array([[2.0, 1.0], [3.0, 1.0]])
    # [2*2 + 1*4, 3*2 + 1*4] = [8, 10]
    check(f.get_prediction(), [[8.0], [10.0]])


def test_second_call_after_changing_control_matrix():
    f = make_filter(X, F, B)
    u = np.array([[2.0]])
    f.get_prediction(u)
    f.B = np.array([[7.0], [11.0]])
    # F x = [4, 4]; B u = [14, 22]; sum = [18, 26]
    check(f.get_prediction(u), [[18.0], [26.0]])


# LOOKS WRONG: the class warning says "predict does not update the covariance matrix", I would expect an H-infinity filter to propagate P (using F and Q) as part of its recursion, and these tests of the predicted state are no evidence that the filter as a whole is correct.

# NOT SETTLED: the documentation gives no prediction formula or attribute names, so these tests assume x_next = F x + B u using `x`, `F` and `B`; can the author state this in the get_prediction docstring?
