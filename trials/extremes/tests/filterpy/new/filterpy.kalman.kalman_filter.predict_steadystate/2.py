import numpy as np
import pytest

from filterpy.kalman.kalman_filter import predict_steadystate


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


F2 = np.array([[1.0, 1.0],
               [0.0, 1.0]])
B2 = np.array([[0.5],
               [1.0]])


def test_all_defaults_leave_state_unchanged():
    x = np.array([2.0, -3.0])
    # F = 1, u = 0: 1*x + 0 = [2, -3]
    check(predict_steadystate(x), [2.0, -3.0])


def test_scalar_with_control():
    # 2*3 + 0.5*5 = 6 + 2.5 = 8.5
    check(predict_steadystate(3.0, F=2.0, u=5.0, B=0.5), 8.5)


def test_matrix_transition_without_control():
    x = np.array([2.0, 3.0])
    # [1*2 + 1*3, 0*2 + 1*3] = [5, 3]
    check(predict_steadystate(x, F=F2), [5.0, 3.0])


def test_matrix_transition_with_control_1d_state():
    x = np.array([2.0, 3.0])
    u = np.array([4.0])
    # Fx = [5, 3]; Bu = [0.5*4, 1*4] = [2, 4]; sum = [7, 7]
    check(predict_steadystate(x, F=F2, u=u, B=B2), [7.0, 7.0])


def test_matrix_transition_with_control_column_state():
    x = np.array([[2.0], [3.0]])
    u = np.array([[4.0]])
    # Fx = [[5], [3]]; Bu = [[2], [4]]; sum = [[7], [7]]
    got = predict_steadystate(x, F=F2, u=u, B=B2)
    assert np.shape(got) == (2, 1)
    check(got, [[7.0], [7.0]])


def test_non_symmetric_transition_and_multidimensional_control():
    x = np.array([1.0, 2.0])
    F = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0, 6.0], [7.0, 8.0]])
    u = np.array([1.0, -1.0])
    # Fx = [1*1 + 2*2, 3*1 + 4*2] = [5, 11]
    # Bu = [5 - 6, 7 - 8] = [-1, -1]; sum = [4, 10]
    check(predict_steadystate(x, F=F, u=u, B=B), [4.0, 10.0])


def test_very_small_values():
    x = np.array([2e-12, 3e-12])
    u = np.array([4e-12])
    # Fx = [5e-12, 3e-12]; Bu = [2e-12, 4e-12]; sum = [7e-12, 7e-12]
    check(predict_steadystate(x, F=F2, u=u, B=B2), [7e-12, 7e-12])


def test_very_large_values():
    x = np.array([2e12, 3e12])
    u = np.array([4e12])
    # Fx = [5e12, 3e12]; Bu = [2e12, 4e12]; sum = [7e12, 7e12]
    check(predict_steadystate(x, F=F2, u=u, B=B2), [7e12, 7e12])


def test_second_call_with_changed_control():
    x = np.array([2.0, 3.0])
    # [5, 3] + [0.5*4, 4] = [7, 7]
    check(predict_steadystate(x, F=F2, u=np.array([4.0]), B=B2), [7.0, 7.0])
    # [5, 3] + [0.5*10, 10] = [10, 13]
    check(predict_steadystate(x, F=F2, u=np.array([10.0]), B=B2), [10.0, 13.0])


def test_second_call_with_changed_transition():
    x = np.array([2.0, 3.0])
    # F2 x = [5, 3]
    check(predict_steadystate(x, F=F2), [5.0, 3.0])
    F_new = np.array([[1.0, 2.0], [0.0, 1.0]])
    # [2 + 2*3, 3] = [8, 3]
    check(predict_steadystate(x, F=F_new), [8.0, 3.0])


# LOOKS WRONG: B is documented as "default 0.", but the signature has B=1; I would expect them to agree, since with a nonzero u and no B the result is either Fx + u or Fx.
# LOOKS WRONG: P (covariance matrix) is listed under Parameters, but the signature has no P; I would expect it to be removed, since this steady state form only computes x.
