import numpy as np
import pytest

import control as ct
from control.statefbk import ctrb


def check(got, expected):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def three_state_system():
    A = np.array([[0.0, 1.0, 0.0],
                  [0.0, 0.0, 1.0],
                  [-1.0, -2.0, -3.0]])
    B = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    return A, B


# B  = [[1, 0], [0, 1], [1, 1]]
# AB : row0 = B row1 = [0, 1]; row1 = B row2 = [1, 1];
#      row2 = -[1,0] - 2*[0,1] - 3*[1,1] = [-4, -5]
# A^2B : row0 = AB row1 = [1, 1]; row1 = AB row2 = [-4, -5];
#        row2 = -[0,1] - 2*[1,1] - 3*[-4,-5] = [10, 12]
FULL_3 = [[1, 0, 0, 1, 1, 1],
          [0, 1, 1, 1, -4, -5],
          [1, 1, -4, -5, 10, 12]]


def test_single_input_two_states():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    # AB = [1*5 + 2*7, 3*5 + 4*7] = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])


def test_nested_list_inputs():
    # AB = [1*5 + 2*7, 3*5 + 4*7] = [19, 43]
    check(ctrb([[1, 2], [3, 4]], [[5], [7]]), [[5, 19], [7, 43]])


def test_string_inputs():
    # AB = [1*5 + 2*7, 3*5 + 4*7] = [19, 43]
    check(ctrb("1 2; 3 4", "5; 7"), [[5, 19], [7, 43]])


def test_multiple_inputs_three_states():
    A, B = three_state_system()
    check(ctrb(A, B), FULL_3)


def test_one_state():
    # n = 1, so C = B
    check(ctrb([[3.0]], [[2.0]]), [[2]])


def test_uncontrollable_system():
    A = [[1.0, 0.0], [0.0, 1.0]]
    B = [[1.0], [1.0]]
    # AB = I*B = [1, 1]
    C = ctrb(A, B)
    check(C, [[1, 1], [1, 1]])
    assert np.linalg.matrix_rank(C) == 1


@pytest.mark.parametrize("t", [1, 2, 3])
def test_time_horizon(t):
    A, B = three_state_system()
    # horizon t keeps B ... A^(t-1) B, i.e. the first 2*t columns (2 inputs)
    check(ctrb(A, B, t=t), np.array(FULL_3)[:, :2 * t])


def test_horizon_none_is_full():
    A, B = three_state_system()
    check(ctrb(A, B, t=None), FULL_3)


def test_documented_example():
    G = ct.tf2ss([1], [1, 2, 3])
    C = ctrb(G.A, G.B)
    assert C.shape == (2, 2)
    assert np.linalg.matrix_rank(C) == 2


def test_very_small_values():
    A = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e-12
    B = np.array([[5.0], [7.0]]) * 1e-12
    # B = [5e-12, 7e-12]; AB = [19, 43] * 1e-12 * 1e-12 = [19e-24, 43e-24]
    check(ctrb(A, B), [[5e-12, 19e-24], [7e-12, 43e-24]])


def test_very_large_values():
    A = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e12
    B = np.array([[5.0], [7.0]]) * 1e12
    # B = [5e12, 7e12]; AB = [19, 43] * 1e12 * 1e12 = [19e24, 43e24]
    check(ctrb(A, B), [[5e12, 19e24], [7e12, 43e24]])


def test_second_call_after_changing_B_in_place():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    # AB = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])
    B[:] = [[1.0], [0.0]]
    # AB = first column of A = [1, 3]
    check(ctrb(A, B), [[1, 1], [0, 3]])


def test_second_call_after_changing_A_in_place():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    # AB = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])
    A[0, 0] = 2.0
    # AB = [2*5 + 2*7, 3*5 + 4*7] = [24, 43]
    check(ctrb(A, B), [[5, 24], [7, 43]])


def test_second_call_after_changing_horizon():
    A, B = three_state_system()
    check(ctrb(A, B, t=1), np.array(FULL_3)[:, :2])
    check(ctrb(A, B), FULL_3)
    check(ctrb(A, B, t=2), np.array(FULL_3)[:, :4])
