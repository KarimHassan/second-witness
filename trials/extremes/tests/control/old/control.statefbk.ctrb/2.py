import numpy as np
import pytest

import control
from control.statefbk import ctrb


A3 = [[0, 1, 0], [0, 0, 1], [-6, -11, -6]]
B3 = [[0], [0], [1]]

AM = [[1, 1, 0], [0, 1, 0], [0, 0, 2]]
BM = [[1, 0], [0, 1], [1, 1]]


def check(C, expected):
    expected = np.array(expected, dtype=float)
    assert isinstance(C, np.ndarray)
    assert not isinstance(C, np.matrix)
    assert C.ndim == 2
    assert C.shape == expected.shape
    np.testing.assert_allclose(C, expected, rtol=1e-12, atol=1e-12)


def test_two_state_single_input():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5], [7]])
    # AB = [1*5 + 2*7, 3*5 + 4*7] = [19, 43]; C = [B, AB]
    check(ctrb(A, B), [[5, 19], [7, 43]])


def test_three_state_single_input():
    # B = [0, 0, 1]'
    # AB = [0, 1, -6]'
    # A^2 B = A [0, 1, -6]' = [1, -6, -11*1 + (-6)*(-6) = 25]'
    check(ctrb(A3, B3), [[0, 0, 1], [0, 1, -6], [1, -6, 25]])


def test_multiple_inputs():
    # B    = [[1, 0], [0, 1], [1, 1]]
    # AB   = [[1+0, 0+1], [0, 1], [2*1, 2*1]] = [[1, 1], [0, 1], [2, 2]]
    # A^2B = [[1+0, 1+1], [0, 1], [2*2, 2*2]] = [[1, 2], [0, 1], [4, 4]]
    expected = [[1, 0, 1, 1, 1, 2],
                [0, 1, 0, 1, 0, 1],
                [1, 1, 2, 2, 4, 4]]
    check(ctrb(AM, BM), expected)


def test_scalar_system():
    # n = 1, so C = B = [[2]]
    check(ctrb([[3]], [[2]]), [[2]])


def test_non_integer_entries():
    A = [[0.5, 0.0], [0.0, -0.25]]
    B = [[2.0], [4.0]]
    # AB = [0.5*2, -0.25*4] = [1, -1]
    check(ctrb(A, B), [[2, 1], [4, -1]])


def test_string_inputs():
    # "1 2; 3 4" is [[1, 2], [3, 4]] and "5; 7" is [[5], [7]]
    # AB = [5 + 14, 15 + 28] = [19, 43]
    check(ctrb("1 2; 3 4", "5; 7"), [[5, 19], [7, 43]])


def test_t_none_explicit():
    # t=None gives the full horizon n = 3
    check(ctrb(A3, B3, t=None), [[0, 0, 1], [0, 1, -6], [1, -6, 25]])


def test_t_equal_to_number_of_states():
    # t = n = 3: [B, AB, A^2 B]
    check(ctrb(A3, B3, t=3), [[0, 0, 1], [0, 1, -6], [1, -6, 25]])


def test_t_one_returns_B():
    # horizon 1: [B]
    check(ctrb(A3, B3, t=1), [[0], [0], [1]])


def test_t_two_truncates():
    # horizon 2: [B, AB], with AB = [0, 1, -6]'
    check(ctrb(A3, B3, t=2), [[0, 0], [0, 1], [1, -6]])


def test_t_two_multiple_inputs():
    # horizon 2 with 2 inputs: [B, AB], shape 3 x (2*2)
    expected = [[1, 0, 1, 1],
                [0, 1, 0, 1],
                [1, 1, 2, 2]]
    check(ctrb(AM, BM, t=2), expected)


def test_uncontrollable_system_rank():
    A = [[1, 0], [0, 2]]
    B = [[1], [0]]
    # AB = [1, 0]', so C = [[1, 1], [0, 0]], rank 1
    C = ctrb(A, B)
    check(C, [[1, 1], [0, 0]])
    assert np.linalg.matrix_rank(C) == 1


def test_documented_example():
    G = control.tf2ss([1], [1, 2, 3])
    C = ctrb(G.A, G.B)
    # second-order denominator, no cancellation: 2 states, 1 input, rank 2
    assert C.shape == (2, 2)
    assert np.linalg.matrix_rank(C) == 2


# NOT SETTLED: the docs do not say how a 1-D `B` of length n is read, so should it be treated as a single input column or rejected?
