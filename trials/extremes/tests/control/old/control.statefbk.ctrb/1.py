import numpy as np
import pytest

import control as ct
from control.statefbk import ctrb


def test_two_state_single_input():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [6.0]])
    # AB = [1*5 + 2*6, 3*5 + 4*6] = [17, 39]; C = [B, AB]
    expected = np.array([[5.0, 17.0], [6.0, 39.0]])
    np.testing.assert_allclose(ctrb(A, B), expected)


def test_three_state_companion_form():
    A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, -2.0, -3.0]])
    B = np.array([[0.0], [0.0], [1.0]])
    # B = [0, 0, 1]
    # AB = [0, 1, -3]
    # A^2 B = [1, -3, -1*0 - 2*1 - 3*(-3) = 7]
    expected = np.array([[0.0, 0.0, 1.0],
                         [0.0, 1.0, -3.0],
                         [1.0, -3.0, 7.0]])
    np.testing.assert_allclose(ctrb(A, B), expected)


def test_multi_input_block_ordering():
    A = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    # AB rows: [1+0, 0+1], [2*0, 2*1], [3*1, 3*1] = [1,1], [0,2], [3,3]
    # A^2 B rows: [1+0, 1+2], [2*0, 2*2], [3*3, 3*3] = [1,3], [0,4], [9,9]
    expected = np.array([[1.0, 0.0, 1.0, 1.0, 1.0, 3.0],
                         [0.0, 1.0, 0.0, 2.0, 0.0, 4.0],
                         [1.0, 1.0, 3.0, 3.0, 9.0, 9.0]])
    result = ctrb(A, B)
    assert result.shape == (3, 6)  # n x (n*m) = 3 x (3*2)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("t", [1, 2, 3])
def test_time_horizon_truncates_blocks(t):
    A = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    # Same blocks B, AB, A^2 B as worked out above; keep the first t (2 columns each)
    full = np.array([[1.0, 0.0, 1.0, 1.0, 1.0, 3.0],
                     [0.0, 1.0, 0.0, 2.0, 0.0, 4.0],
                     [1.0, 1.0, 3.0, 3.0, 9.0, 9.0]])
    result = ctrb(A, B, t=t)
    assert result.shape == (3, 2 * t)
    np.testing.assert_allclose(result, full[:, :2 * t])


def test_default_horizon_equals_number_of_states():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [6.0]])
    # default t = n = 2
    np.testing.assert_allclose(ctrb(A, B, t=None), ctrb(A, B, t=2))


def test_nested_list_inputs():
    # AB = [0*0 + 1*1, -2*0 - 3*1] = [1, -3]
    expected = np.array([[0.0, 1.0], [1.0, -3.0]])
    np.testing.assert_allclose(ctrb([[0, 1], [-2, -3]], [[0], [1]]), expected)


def test_string_inputs():
    # AB = [0*0 + 1*1, -2*0 - 3*1] = [1, -3]
    expected = np.array([[0.0, 1.0], [1.0, -3.0]])
    np.testing.assert_allclose(ctrb("0 1; -2 -3", "0; 1"), expected)


def test_returns_2d_array():
    result = ctrb([[2.0]], [[3.0]])
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    # n = 1, so C = B = [[3]]
    np.testing.assert_allclose(result, [[3.0]])


def test_uncontrollable_system_is_rank_deficient():
    A = np.eye(2)
    B = np.array([[1.0], [1.0]])
    # AB = B = [1, 1], so both columns are equal and the rank is 1
    result = ctrb(A, B)
    np.testing.assert_allclose(result, [[1.0, 1.0], [1.0, 1.0]])
    assert np.linalg.matrix_rank(result) == 1


def test_inputs_are_not_modified():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0], [6.0]])
    ctrb(A, B)
    np.testing.assert_array_equal(A, [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(B, [[5.0], [6.0]])


def test_documented_example():
    G = ct.tf2ss([1], [1, 2, 3])
    C = ctrb(G.A, G.B)
    # second-order denominator gives 2 states; a minimal realization has rank 2
    assert C.shape == (2, 2)
    assert np.linalg.matrix_rank(C) == 2


# NOT SETTLED: a one-dimensional B of length n is array_like, but the documentation does not give its orientation; should it be treated as a single input column or rejected?
