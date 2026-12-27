import numpy as np
import pytest

import control as ct
from control.statefbk import ctrb


def check(got, expected):
    got = np.asarray(got)
    expected = np.asarray(expected, dtype=float)
    assert got.ndim == 2
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=0)


def test_two_state_single_input():
    A = [[1, 2], [3, 4]]
    B = [[5], [7]]
    # AB = [1*5 + 2*7, 3*5 + 4*7] = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])


def test_three_state_single_input():
    A = np.array([[1, 2, 0], [0, 1, 1], [1, 0, 2]])
    B = np.array([[1], [0], [2]])
    # AB = [1*1, 1*2, 1*1 + 2*2] = [1, 2, 5]
    # A^2 B = A [1, 2, 5] = [1 + 2*2, 2 + 5, 1 + 2*5] = [5, 7, 11]
    check(ctrb(A, B), [[1, 1, 5],
                       [0, 2, 7],
                       [2, 5, 11]])


def test_multiple_inputs_block_ordering():
    A = np.array([[1, 2, 0], [0, 1, 1], [1, 0, 2]])
    B = np.array([[1, 0], [0, 1], [2, 0]])
    # AB = [[1, 2], [2, 1], [5, 0]]
    # A^2 B: A [1, 2, 5] = [5, 7, 11]; A [2, 1, 0] = [4, 1, 2]
    check(ctrb(A, B), [[1, 0, 1, 2, 5, 4],
                       [0, 1, 2, 1, 7, 1],
                       [2, 0, 5, 0, 11, 2]])


def test_scalar_system():
    # n = 1, so the matrix is just B
    check(ctrb([[3]], [[4]]), [[4]])


def test_string_inputs():
    # same system as the two-state case: AB = [19, 43]
    check(ctrb("1 2; 3 4", "5; 7"), [[5, 19], [7, 43]])


@pytest.mark.parametrize("t, columns", [(1, 1), (2, 2), (3, 3)])
def test_time_horizon(t, columns):
    A = [[1, 2, 0], [0, 1, 1], [1, 0, 2]]
    B = [[1], [0], [2]]
    # full matrix [B, AB, A^2 B]; horizon t keeps the first t blocks
    full = np.array([[1, 1, 5], [0, 2, 7], [2, 5, 11]])
    check(ctrb(A, B, t=t), full[:, :columns])


def test_time_horizon_multiple_inputs():
    A = [[1, 2, 0], [0, 1, 1], [1, 0, 2]]
    B = [[1, 0], [0, 1], [2, 0]]
    # t = 2 gives [B, AB], 2 blocks of 2 columns each
    check(ctrb(A, B, t=2), [[1, 0, 1, 2],
                            [0, 1, 2, 1],
                            [2, 0, 5, 0]])


def test_none_horizon_equals_full_horizon():
    A = [[1, 2], [3, 4]]
    B = [[5], [7]]
    # n = 2, so t=None and t=2 both give [B, AB] with AB = [19, 43]
    check(ctrb(A, B, t=None), [[5, 19], [7, 43]])
    check(ctrb(A, B, t=2), [[5, 19], [7, 43]])


def test_docstring_example_rank():
    G = ct.tf2ss([1], [1, 2, 3])
    C = ctrb(G.A, G.B)
    # second-order system with no pole-zero cancellation: rank 2
    assert np.linalg.matrix_rank(C) == 2


def test_uncontrollable_system():
    # AB = [1*1, 2*0] = [1, 0], parallel to B
    C = ctrb([[1, 0], [0, 2]], [[1], [0]])
    check(C, [[1, 1], [0, 0]])
    assert np.linalg.matrix_rank(C) == 1


def test_very_small_values():
    A = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e-12
    B = np.array([[5.0], [7.0]]) * 1e-12
    # B = [5e-12, 7e-12]; AB = [19, 43] * 1e-12 * 1e-12
    check(ctrb(A, B), [[5e-12, 19e-24],
                       [7e-12, 43e-24]])


def test_very_large_values():
    A = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e12
    B = np.array([[5.0], [7.0]]) * 1e12
    # B = [5e12, 7e12]; AB = [19, 43] * 1e12 * 1e12
    check(ctrb(A, B), [[5e12, 19e24],
                       [7e12, 43e24]])


def test_second_call_after_changing_inputs():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    # AB = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])
    A[0, 0] = 2.0
    # AB = [2*5 + 2*7, 43] = [24, 43]
    check(ctrb(A, B), [[5, 24], [7, 43]])
    B[1, 0] = 1.0
    # AB = [2*5 + 2*1, 3*5 + 4*1] = [12, 19]
    check(ctrb(A, B), [[5, 12], [1, 19]])


def test_second_call_after_changing_horizon():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    # t = 1 gives B only
    check(ctrb(A, B, t=1), [[5], [7]])
    # default horizon n = 2 gives [B, AB], AB = [19, 43]
    check(ctrb(A, B), [[5, 19], [7, 43]])


def test_inputs_not_modified():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [7.0]])
    ctrb(A, B)
    np.testing.assert_array_equal(A, [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(B, [[5.0], [7.0]])
