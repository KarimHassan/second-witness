import numpy as np
import pytest

from filterpy.kalman.kalman_filter import predict_steadystate


def check(result, expected):
    expected = np.asarray(expected, dtype=float)
    assert np.shape(result) == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_defaults_leave_state_unchanged():
    x = np.array([[2.0], [-3.0]])
    # F defaults to 1 and u to 0: x' = 1*x + 0 = [2, -3]
    check(predict_steadystate(x), [[2.0], [-3.0]])


def test_scalar_state_with_scalar_model():
    # x' = F*x + B*u = 2*3 + 5*7 = 6 + 35 = 41
    result = predict_steadystate(3.0, F=2.0, u=7.0, B=5.0)
    assert result == pytest.approx(41.0)


def test_state_transition_column_vector():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 0.5], [0.0, 1.0]])
    # row 0: 1*1 + 0.5*2 = 2
    # row 1: 0*1 + 1*2 = 2
    check(predict_steadystate(x, F=F), [[2.0], [2.0]])


def test_state_transition_one_dimensional_vector():
    x = np.array([1.0, 2.0])
    F = np.array([[1.0, 2.0], [3.0, 4.0]])
    # row 0: 1*1 + 2*2 = 5
    # row 1: 3*1 + 4*2 = 11
    check(predict_steadystate(x, F=F), [5.0, 11.0])


def test_control_input_with_column_control_matrix():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    u = np.array([[4.0]])
    # Fx = [1+2, 2] = [3, 2]
    # Bu = [0.5*4, 1*4] = [2, 4]
    # x' = [3+2, 2+4] = [5, 6]
    check(predict_steadystate(x, F=F, u=u, B=B), [[5.0], [6.0]])


def test_control_input_with_square_control_matrix():
    x = np.array([[1.0], [-1.0]])
    F = np.array([[2.0, 0.0], [1.0, 3.0]])
    B = np.array([[1.0, 2.0], [3.0, 4.0]])
    u = np.array([[5.0], [6.0]])
    # Fx = [2*1 + 0*(-1), 1*1 + 3*(-1)] = [2, -2]
    # Bu = [1*5 + 2*6, 3*5 + 4*6] = [17, 39]
    # x' = [19, 37]
    check(predict_steadystate(x, F=F, u=u, B=B), [[19.0], [37.0]])


def test_scalar_control_with_column_control_matrix():
    x = np.array([[1.0], [2.0]])
    B = np.array([[0.5], [1.0]])
    # x' = x + B*3 = [1+1.5, 2+3] = [2.5, 5]
    check(predict_steadystate(x, u=3.0, B=B), [[2.5], [5.0]])


def test_default_control_with_square_control_matrix_keeps_column_shape():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[1.0, 2.0], [3.0, 4.0]])
    # u = 0, so there is no control input: x' = Fx = [1+2, 2] = [3, 2]
    check(predict_steadystate(x, F=F, B=B), [[3.0], [2.0]])


def test_default_control_with_square_control_matrix_keeps_1d_shape():
    x = np.array([1.0, 2.0])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[1.0, 2.0], [3.0, 4.0]])
    # u = 0, so there is no control input: x' = Fx = [1+2, 2] = [3, 2]
    check(predict_steadystate(x, F=F, B=B), [3.0, 2.0])


# LOOKS WRONG: B is documented as "default 0.", but the signature has B=1; I would expect them to agree, because the choice decides whether a supplied u affects the state when B is omitted.
# LOOKS WRONG: P is listed as a parameter, but the signature has no P; I would expect it to be removed, since this steady state form only computes x.
