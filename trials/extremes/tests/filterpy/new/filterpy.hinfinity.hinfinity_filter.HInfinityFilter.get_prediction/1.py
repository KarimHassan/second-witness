import numpy as np
import pytest

from filterpy.hinfinity.hinfinity_filter import HInfinityFilter


def make_filter(x, F):
    x = np.array(x, dtype=float).reshape(-1, 1)
    f = HInfinityFilter(dim_x=x.shape[0], dim_z=1, gamma=0.1)
    f.x = x
    f.F = np.array(F, dtype=float)
    # No control model unless a test sets one.
    f.B = 0
    return f


def set_identity_control(f):
    # With an identity control matrix the prediction is F x + u.
    # B and G are both common names for this matrix.
    n = f.x.shape[0]
    f.B = np.eye(n)
    f.G = np.eye(n)


def column(values):
    return np.array(values, dtype=float).reshape(-1, 1)


def check(got, expected):
    assert np.shape(got) == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_prediction_without_control():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    # [2*5 + 1*7, 3*5 + 4*7] = [17, 43]
    check(f.get_prediction(), column([17, 43]))


def test_prediction_three_states():
    f = make_filter([1, 2, 4], [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]])
    # [1 + 2 + 0.5*4, 2 + 4, 4] = [5, 6, 4]
    check(f.get_prediction(), column([5, 6, 4]))


def test_prediction_one_state():
    f = make_filter([3], [[-2]])
    # -2 * 3 = -6
    check(f.get_prediction(), column([-6]))


def test_prediction_with_control():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    set_identity_control(f)
    # F x + u = [17 + 10, 43 + 20] = [27, 63]
    check(f.get_prediction(column([10, 20])), column([27, 63]))


def test_omitted_control_with_control_matrix_set():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    set_identity_control(f)
    # No control input: F x = [17, 43], still a 2x1 state vector
    check(f.get_prediction(), column([17, 43]))


def test_does_not_alter_state():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    set_identity_control(f)
    x_before = f.x.copy()
    F_before = f.F.copy()
    P_before = np.copy(f.P)
    u = column([10, 20])

    f.get_prediction(u)

    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.F, F_before)
    np.testing.assert_array_equal(f.P, P_before)
    np.testing.assert_array_equal(u, column([10, 20]))


def test_repeated_call_gives_same_result():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    # F x = [17, 43] both times, since the state is not advanced
    check(f.get_prediction(), column([17, 43]))
    check(f.get_prediction(), column([17, 43]))


def test_very_small_state_and_control():
    f = make_filter([5e-12, 7e-12], [[2, 1], [3, 4]])
    set_identity_control(f)
    # [17e-12 + 10e-12, 43e-12 + 20e-12] = [27e-12, 63e-12]
    check(f.get_prediction(column([10e-12, 20e-12])), column([27e-12, 63e-12]))


def test_very_large_state_and_control():
    f = make_filter([5e12, 7e12], [[2, 1], [3, 4]])
    set_identity_control(f)
    # [17e12 + 10e12, 43e12 + 20e12] = [27e12, 63e12]
    check(f.get_prediction(column([10e12, 20e12])), column([27e12, 63e12]))


def test_second_call_after_changing_state():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    f.get_prediction()
    f.x = column([1, 1])
    # [2*1 + 1*1, 3*1 + 4*1] = [3, 7]
    check(f.get_prediction(), column([3, 7]))


def test_second_call_after_changing_transition_matrix():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    f.get_prediction()
    f.F = np.array([[0.0, 1.0], [1.0, 0.0]])
    # Swaps the two states: [7, 5]
    check(f.get_prediction(), column([7, 5]))


def test_second_call_after_changing_control():
    f = make_filter([5, 7], [[2, 1], [3, 4]])
    set_identity_control(f)
    f.get_prediction(column([10, 20]))
    # [17 - 1, 43 + 2] = [16, 45]
    check(f.get_prediction(column([-1, 2])), column([16, 45]))


# LOOKS WRONG: the class warning says "I do not believe this code is correct. DO NOT USE THIS", but these tests are meant as evidence of correctness; passing tests for get_prediction would cover only the state prediction, not the H-infinity filter or its covariance.

# NOT SETTLED: how u enters the prediction is not stated; is it F x + B u, and which attribute holds the control matrix (the tests assume identity B or G, giving F x + u)?
