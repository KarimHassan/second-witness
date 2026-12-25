import itertools

import numpy as np
import pytest

from skrf.network import connect_s


def as_s(matrix, nfreq=1):
    """Repeat one n x n matrix into an f x n x n complex array."""
    return np.tile(np.asarray(matrix, dtype=complex), (nfreq, 1, 1))


def random_s(nfreq, n, seed):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((nfreq, n, n)) + 1j * rng.standard_normal((nfreq, n, n))
    # Spectral norm 0.8 keeps every network passive and every connection solvable.
    return 0.8 * s / np.linalg.norm(s, ord=2, axis=(1, 2))[:, None, None]


def assert_equal_up_to_port_order(actual, expected):
    """The result's port order is not documented, so accept any single relabelling."""
    assert actual.shape == expected.shape
    n = expected.shape[1]
    for perm in itertools.permutations(range(n)):
        p = list(perm)
        if np.allclose(actual[:, p][:, :, p], expected, rtol=1e-9, atol=1e-10):
            return
    pytest.fail(f"no port ordering matches\nactual={actual}\nexpected={expected}")


def wave_solution(A, k, B, l, num=1):
    """Solve the connection directly from b = S a and the joint conditions."""
    nf, na, nb = A.shape[0], A.shape[1], B.shape[1]
    S = np.zeros((nf, na + nb, na + nb), dtype=complex)
    S[:, :na, :na] = A
    S[:, na:, na:] = B
    inner = [k + i for i in range(num)] + [na + l + i for i in range(num)]
    outer = [p for p in range(na + nb) if p not in inner]
    # Joined ports exchange waves: a_i = P b_i, pairing k+i with l+i.
    P = np.zeros((2 * num, 2 * num))
    P[:num, num:] = np.eye(num)
    P[num:, :num] = np.eye(num)
    See = S[:, outer][:, :, outer]
    Sei = S[:, outer][:, :, inner]
    Sie = S[:, inner][:, :, outer]
    Sii = S[:, inner][:, :, inner]
    # b_i = S_ie a_e + S_ii P b_i
    # C = S_ee + S_ei P (I - S_ii P)^-1 S_ie
    return See + Sei @ P @ np.linalg.solve(np.eye(2 * num) - Sii @ P, Sie)


def test_two_port_terminated_at_port_1():
    A = as_s([[0.1, 0.8], [0.7, 0.2]])
    load = as_s([[0.5]])
    # S11 + S12*S21*G/(1 - S22*G) = 0.1 + 0.8*0.7*0.5/(1 - 0.2*0.5)
    #                             = 0.1 + 0.28/0.9
    expected = as_s([[0.1 + 0.28 / 0.9]])
    result = connect_s(A, 1, load, 0)
    assert result.shape == (1, 1, 1)
    np.testing.assert_allclose(result, expected)


def test_two_port_terminated_at_port_0():
    A = as_s([[0.1, 0.8], [0.7, 0.2]])
    load = as_s([[0.5]])
    # S22 + S21*S12*G/(1 - S11*G) = 0.2 + 0.7*0.8*0.5/(1 - 0.1*0.5)
    #                             = 0.2 + 0.28/0.95
    expected = as_s([[0.2 + 0.28 / 0.95]])
    np.testing.assert_allclose(connect_s(A, 0, load, 0), expected)


def test_one_port_as_first_argument():
    load = as_s([[0.5j]])
    B = as_s([[0.1, 0.8], [0.7, 0.2]])
    # 0.1 + 0.8*0.7*0.5j/(1 - 0.2*0.5j) = 0.1 + 0.28j/(1 - 0.1j)
    expected = as_s([[0.1 + 0.28j / (1 - 0.1j)]])
    np.testing.assert_allclose(connect_s(load, 0, B, 1 - 1), expected)


def test_cascade_of_two_two_ports():
    A = as_s([[0.1, 0.6], [0.7, 0.2]])
    B = as_s([[0.3, 0.8], [0.9, 0.4]])
    # D = 1 - A22*B11 = 1 - 0.2*0.3 = 0.94
    expected = as_s([
        # A11 + A12*B11*A21/D = 0.1 + 0.6*0.3*0.7/0.94 ; A12*B12/D = 0.6*0.8/0.94
        [0.1 + 0.126 / 0.94, 0.48 / 0.94],
        # B21*A21/D = 0.9*0.7/0.94 ; B22 + B21*A22*B12/D = 0.4 + 0.9*0.2*0.8/0.94
        [0.63 / 0.94, 0.4 + 0.144 / 0.94],
    ])
    assert_equal_up_to_port_order(connect_s(A, 1, B, 0), expected)


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("l", [0, 1])
def test_ideal_thru_leaves_network_unchanged(k, l):
    A = random_s(3, 3, seed=1)
    # Matched lossless thru: S11 = S22 = 0, S12 = S21 = 1
    thru = as_s([[0, 1], [1, 0]], nfreq=3)
    # A zero-length matched line only renames port k, so the result is A.
    assert_equal_up_to_port_order(connect_s(A, k, thru, l), A)


def test_matched_load_deletes_row_and_column():
    A = random_s(2, 3, seed=2)
    load = np.zeros((2, 1, 1), dtype=complex)
    # G = 0 reflects nothing, so C = A without row 1 and column 1.
    expected = A[:, [0, 2]][:, :, [0, 2]]
    assert_equal_up_to_port_order(connect_s(A, 1, load, 0), expected)


def test_each_frequency_is_solved_separately():
    A = np.array([[[0, 1], [1, 0]], [[0.2, 0.5], [0.5, 0.4]]], dtype=complex)
    load = np.array([[[0.3]], [[0.5]]], dtype=complex)
    expected = np.array([
        # 0 + 1*1*0.3/(1 - 0*0.3) = 0.3
        [[0.3]],
        # 0.2 + 0.5*0.5*0.5/(1 - 0.4*0.5) = 0.2 + 0.125/0.8 = 0.35625
        [[0.35625]],
    ])
    np.testing.assert_allclose(connect_s(A, 1, load, 0), expected)


@pytest.mark.parametrize(
    "na, k, nb, l",
    [(2, 0, 2, 1), (3, 1, 2, 0), (2, 1, 3, 2), (3, 2, 3, 0), (4, 1, 3, 1)],
)
def test_general_single_connection(na, k, nb, l):
    A = random_s(4, na, seed=10)
    B = random_s(4, nb, seed=11)
    result = connect_s(A, k, B, l)
    # nports = na + nb - 2
    assert result.shape == (4, na + nb - 2, na + nb - 2)
    assert_equal_up_to_port_order(result, wave_solution(A, k, B, l))


def test_two_connections_to_distinct_loads():
    A = as_s([
        [0.1, 0.0, 0.5, 0.0],
        [0.0, 0.2, 0.0, 0.6],
        [0.5, 0.0, 0.3, 0.0],
        [0.0, 0.6, 0.0, 0.4],
    ])
    B = as_s([[0.5, 0.0], [0.0, -0.5]])
    # Two independent paths: A port 2 sees +0.5, A port 3 sees -0.5.
    expected = as_s([
        # 0.1 + 0.5*0.5*0.5/(1 - 0.3*0.5) = 0.1 + 0.125/0.85
        [0.1 + 0.125 / 0.85, 0.0],
        # 0.2 + 0.6*0.6*(-0.5)/(1 - 0.4*(-0.5)) = 0.2 - 0.18/1.2 = 0.05
        [0.0, 0.05],
    ])
    assert_equal_up_to_port_order(connect_s(A, 2, B, 0, num=2), expected)


def test_double_thru_with_num_2_leaves_network_unchanged():
    A = random_s(2, 4, seed=3)
    # Port 0 passes to port 2 and port 1 passes to port 3.
    thru = as_s(
        [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], nfreq=2
    )
    assert_equal_up_to_port_order(connect_s(A, 2, thru, 0, num=2), A)


@pytest.mark.parametrize(
    "na, k, nb, l, num",
    [(3, 0, 3, 1, 2), (4, 1, 3, 0, 2), (5, 2, 4, 1, 3)],
)
def test_general_multiple_connections(na, k, nb, l, num):
    A = random_s(3, na, seed=20)
    B = random_s(3, nb, seed=21)
    result = connect_s(A, k, B, l, num=num)
    # each of the num joints removes one port from each side
    n = na + nb - 2 * num
    assert result.shape == (3, n, n)
    assert_equal_up_to_port_order(result, wave_solution(A, k, B, l, num))


# LOOKS WRONG: "resultant network has nports = (A.rank + B.rank-2)", expected nportsA + nportsB - 2*num, because each of the num connections removes two ports.
# LOOKS WRONG: "A.rank + B.rank" as the port count, expected A.shape[1] + B.shape[1], because an f x n x n ndarray has array rank 3 whatever n is.
# NOT SETTLED: The order of the result's ports is not stated; are A's remaining ports followed by B's, or are B's ports inserted at position k?
