import numpy as np
import pytest

from filterpy.kalman.kalman_filter import predict_steadystate


def check(result, expected):
    result = np.asarray(result)
    expected = np.asarray(expected, dtype=float)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_defaults_leave_state_unchanged():
    x = np.array([[2.0], [-3.0]])
    # F = 1, u = 0, so x' = 1*x = [2, -3]
    check(predict_steadystate(x), [[2.0], [-3.0]])


def test_scalar_state_with_control():
    # x' = F*x + B*u = 3*2 + 5*4 = 26
    result = predict_steadystate(2.0, F=3.0, u=4.0, B=5.0)
    assert result == pytest.approx(26.0)


def test_column_state_transition_without_control():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 3.0], [4.0, 5.0]])
    # [1*1 + 3*2, 4*1 + 5*2] = [7, 14]
    check(predict_steadystate(x, F=F), [[7.0], [14.0]])


def test_one_dimensional_state_transition():
    x = np.array([1.0, 2.0])
    F = np.array([[1.0, 3.0], [4.0, 5.0]])
    # [1*1 + 3*2, 4*1 + 5*2] = [7, 14]
    check(predict_steadystate(x, F=F), [7.0, 14.0])


def test_column_state_with_matrix_control():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[2.0, 0.0], [1.0, 3.0]])
    u = np.array([[4.0], [5.0]])
    # Fx = [1+2, 2] = [3, 2]
    # Bu = [2*4 + 0*5, 1*4 + 3*5] = [8, 19]
    # sum = [11, 21]
    check(predict_steadystate(x, F=F, u=u, B=B), [[11.0], [21.0]])


def test_one_dimensional_state_with_matrix_control():
    x = np.array([1.0, 2.0])
    F = np.array([[2.0, 0.0], [1.0, 1.0]])
    B = np.array([[1.0, 2.0], [3.0, 4.0]])
    u = np.array([5.0, 6.0])
    # Fx = [2, 3]
    # Bu = [5 + 12, 15 + 24] = [17, 39]
    # sum = [19, 42]
    check(predict_steadystate(x, F=F, u=u, B=B), [19.0, 42.0])


def test_scalar_control_with_column_control_matrix():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    # Fx = [3, 2]; Bu = [0.5*4, 1*4] = [2, 4]; sum = [5, 6]
    check(predict_steadystate(x, F=F, u=4.0, B=B), [[5.0], [6.0]])


def test_rectangular_control_matrix():
    x = np.array([[1.0], [1.0], [1.0]])
    F = np.eye(3)
    B = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
    u = np.array([[2.0], [-1.0]])
    # Bu = [2, -2, 3*2 - 4 = 2]; x + Bu = [3, -1, 3]
    check(predict_steadystate(x, F=F, u=u, B=B), [[3.0], [-1.0], [3.0]])


def test_omitted_control_with_control_matrix_adds_nothing():
    x = np.array([[1.0], [2.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[2.0, 0.0], [1.0, 3.0]])
    # u = 0, so x' = Fx = [1+2, 2] = [3, 2]
    check(predict_steadystate(x, F=F, B=B), [[3.0], [2.0]])


def test_zero_state_gets_only_control_input():
    x = np.zeros((2, 1))
    F = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[1.0], [-2.0]])
    # F*0 + B*3 = [3, -6]
    check(predict_steadystate(x, F=F, u=3.0, B=B), [[3.0], [-6.0]])

# LOOKS WRONG: the docstring says B defaults to 0, but the signature says B=1; I would expect one value, since with 0 a supplied u is ignored when B is omitted, while with 1 it is added directly to the state.
# LOOKS WRONG: P is documented as a parameter, but the signature has no P; I would expect it to be removed, since the steady-state form does not use or update the covariance.
