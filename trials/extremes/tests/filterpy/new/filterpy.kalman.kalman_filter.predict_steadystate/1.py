import numpy as np
from numpy.testing import assert_allclose

from filterpy.kalman.kalman_filter import predict_steadystate


F = np.array([[1.0, 0.5],
              [0.0, 1.0]])
B = np.array([[0.5],
              [1.0]])


def test_matrix_transition_without_control():
    x = np.array([[2.0], [4.0]])
    # [1*2 + 0.5*4, 0*2 + 1*4] = [4, 4]
    expected = np.array([[4.0], [4.0]])
    got = predict_steadystate(x, F)
    assert got.shape == (2, 1)
    assert_allclose(got, expected, rtol=1e-12)


def test_matrix_transition_with_control():
    x = np.array([[2.0], [4.0]])
    u = np.array([[3.0]])
    # Fx = [4, 4]; Bu = [0.5*3, 1*3] = [1.5, 3]; sum = [5.5, 7]
    expected = np.array([[5.5], [7.0]])
    got = predict_steadystate(x, F, u, B)
    assert got.shape == (2, 1)
    assert_allclose(got, expected, rtol=1e-12)


def test_one_dimensional_state_vector():
    x = np.array([2.0, 4.0])
    u = np.array([3.0])
    # Fx = [4, 4]; Bu = [1.5, 3]; sum = [5.5, 7]
    expected = np.array([5.5, 7.0])
    got = predict_steadystate(x, F, u, B)
    assert got.shape == (2,)
    assert_allclose(got, expected, rtol=1e-12)


def test_all_defaults_leave_state_unchanged():
    x = np.array([[7.0], [-3.0]])
    # F = 1 and u = 0, so the prior is 1*x + 0 = [7, -3]
    expected = np.array([[7.0], [-3.0]])
    got = predict_steadystate(x)
    assert_allclose(got, expected, rtol=1e-12)


def test_scalar_inputs():
    # 3*2 + 5*4 = 26
    got = predict_steadystate(2.0, F=3.0, u=4.0, B=5.0)
    assert_allclose(got, 26.0, rtol=1e-12)


def test_non_square_control_matrix_with_two_controls():
    x = np.array([[1.0], [2.0]])
    control_matrix = np.array([[1.0, 2.0],
                               [3.0, 4.0]])
    u = np.array([[5.0], [6.0]])
    # Fx = [1 + 0.5*2, 2] = [2, 2]
    # Bu = [1*5 + 2*6, 3*5 + 4*6] = [17, 39]; sum = [19, 41]
    expected = np.array([[19.0], [41.0]])
    got = predict_steadystate(x, F, u, control_matrix)
    assert_allclose(got, expected, rtol=1e-12)


def test_very_small_values():
    x = np.array([[1e-12], [2e-12]])
    u = np.array([[3e-12]])
    # Fx = [1e-12 + 0.5*2e-12, 2e-12] = [2e-12, 2e-12]
    # Bu = [1.5e-12, 3e-12]; sum = [3.5e-12, 5e-12]
    expected = np.array([[3.5e-12], [5e-12]])
    got = predict_steadystate(x, F, u, B)
    assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_very_large_values():
    x = np.array([[1e12], [2e12]])
    u = np.array([[3e12]])
    # Fx = [1e12 + 0.5*2e12, 2e12] = [2e12, 2e12]
    # Bu = [1.5e12, 3e12]; sum = [3.5e12, 5e12]
    expected = np.array([[3.5e12], [5e12]])
    got = predict_steadystate(x, F, u, B)
    assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_second_call_with_changed_control():
    x = np.array([[2.0], [4.0]])
    first = predict_steadystate(x, F, np.array([[3.0]]), B)
    # [4, 4] + [1.5, 3] = [5.5, 7]
    assert_allclose(first, np.array([[5.5], [7.0]]), rtol=1e-12)

    second = predict_steadystate(x, F, np.array([[-2.0]]), B)
    # [4, 4] + [-1, -2] = [3, 2]
    assert_allclose(second, np.array([[3.0], [2.0]]), rtol=1e-12)


def test_second_call_with_changed_transition_matrix():
    x = np.array([[2.0], [4.0]])
    u = np.array([[3.0]])
    predict_steadystate(x, F, u, B)

    new_F = np.array([[2.0, 0.0],
                      [1.0, 3.0]])
    second = predict_steadystate(x, new_F, u, B)
    # new_F x = [2*2, 1*2 + 3*4] = [4, 14]; Bu = [1.5, 3]; sum = [5.5, 17]
    assert_allclose(second, np.array([[5.5], [17.0]]), rtol=1e-12)


# LOOKS WRONG: B is documented as "default 0.", I would expect "default 1" as in the signature B=1, since the two give different results for a non-zero u with B omitted.
# LOOKS WRONG: P is listed as a parameter, I would expect it to be absent, since the signature does not take it and this steady state form computes only x.
