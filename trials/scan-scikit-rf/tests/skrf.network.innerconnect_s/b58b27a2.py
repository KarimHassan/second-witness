import numpy as np
import pytest

from skrf.network import innerconnect_s


def solve_connection(S, k, l):
    """Solve the connected circuit directly from b = S a, a_k = b_l, a_l = b_k.

    The remaining ports are kept in their original relative order.
    """
    ext = [i for i in range(S.shape[1]) if i not in (k, l)]
    con = [k, l]
    swap = np.array([[0, 1], [1, 0]], dtype=complex)
    out = np.empty((S.shape[0], len(ext), len(ext)), dtype=complex)
    for f, s in enumerate(S):
        # b_con = swap a_con = s_ce a_ext + s_cc a_con
        a_con = np.linalg.solve(swap - s[np.ix_(con, con)], s[np.ix_(con, ext)])
        out[f] = s[np.ix_(ext, ext)] + s[np.ix_(ext, con)] @ a_con
    return out


def random_s(nfreq, nports, seed):
    rng = np.random.default_rng(seed)
    shape = (nfreq, nports, nports)
    S = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    # Spectral norm 0.8 (passive), so the connection is well conditioned.
    return 0.8 * S / np.linalg.norm(S, ord=2, axis=(1, 2))[:, None, None]


def test_three_port_to_one_port_hand_computed():
    A = np.array([[[0.1, 0.2, 0.3],
                   [0.4, 0.5, 0.1],
                   [0.2, 0.6, 0.3]]], dtype=complex)
    # With a0 = 1, a1 = b2 and a2 = b1:
    #    0.4*a1 - 0.3*a2 = 0.2
    #   -0.5*a1 + 0.9*a2 = 0.4
    # det = 0.4*0.9 - 0.3*0.5 = 0.21
    # a1 = (0.2*0.9 + 0.3*0.4)/0.21 = 0.30/0.21
    # a2 = (0.4*0.4 + 0.5*0.2)/0.21 = 0.26/0.21
    # b0 = 0.1 + 0.2*a1 + 0.3*a2 = 0.1 + (0.060 + 0.078)/0.21
    expected = np.array([[[0.1 + 0.138 / 0.21]]])
    C = innerconnect_s(A, 1, 2)
    assert C.shape == (1, 1, 1)
    np.testing.assert_allclose(C, expected, atol=1e-12)


def test_cascade_of_two_two_ports():
    A = np.zeros((1, 4, 4), dtype=complex)
    A[0, :2, :2] = [[0.1, 0.4], [0.5, 0.2]]
    A[0, 2:, 2:] = [[0.3, 0.6], [0.7, 0.25]]
    # D = 1 - 0.2*0.3 = 0.94
    expected = np.array([[
        [0.1 + 0.4 * 0.3 * 0.5 / 0.94,   # 0.1 + 0.06/0.94
         0.4 * 0.6 / 0.94],              # 0.24/0.94
        [0.7 * 0.5 / 0.94,               # 0.35/0.94
         0.25 + 0.7 * 0.2 * 0.6 / 0.94], # 0.25 + 0.084/0.94
    ]])
    np.testing.assert_allclose(innerconnect_s(A, 1, 2), expected, atol=1e-12)


def test_joining_two_delay_lines_adds_phase():
    theta1 = np.array([0.2, 0.7, 1.3])
    theta2 = np.array([0.5, 1.1, 2.0])
    A = np.zeros((3, 4, 4), dtype=complex)
    A[:, 0, 1] = A[:, 1, 0] = np.exp(-1j * theta1)
    A[:, 2, 3] = A[:, 3, 2] = np.exp(-1j * theta2)
    expected = np.zeros((3, 2, 2), dtype=complex)
    # Matched lines in series: transmission = exp(-j*(theta1 + theta2))
    expected[:, 0, 1] = expected[:, 1, 0] = np.exp(-1j * (theta1 + theta2))
    np.testing.assert_allclose(innerconnect_s(A, 1, 2), expected, atol=1e-12)


@pytest.mark.parametrize(
    "k, l",
    [(0, 1), (1, 0), (0, 4), (4, 0), (1, 3), (3, 1), (3, 4)],
)
def test_matches_direct_circuit_solution(k, l):
    A = random_s(nfreq=4, nports=5, seed=1)
    C = innerconnect_s(A.copy(), k, l)
    assert C.shape == (4, 3, 3)
    np.testing.assert_allclose(C, solve_connection(A, k, l), atol=1e-10)


def test_swapping_k_and_l_gives_same_network():
    A = random_s(nfreq=3, nports=4, seed=2)
    np.testing.assert_allclose(
        innerconnect_s(A.copy(), 0, 2),
        innerconnect_s(A.copy(), 2, 0),
        atol=1e-10,
    )


def test_reciprocal_network_stays_reciprocal():
    A = random_s(nfreq=3, nports=5, seed=3)
    A = (A + A.transpose(0, 2, 1)) / 2
    C = innerconnect_s(A, 1, 3)
    np.testing.assert_allclose(C, C.transpose(0, 2, 1), atol=1e-10)


def test_lossless_network_stays_lossless():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(3, 5, 5)) + 1j * rng.normal(size=(3, 5, 5))
    A = np.array([np.linalg.qr(z)[0] for z in Z])
    C = innerconnect_s(A, 0, 3)
    identity = np.broadcast_to(np.eye(3), (3, 3, 3))
    np.testing.assert_allclose(C.conj().transpose(0, 2, 1) @ C, identity, atol=1e-8)


# LOOKS WRONG: "See Also" calls innerconnect_s_lstsq the "actual S-parameter connection algorithm using lstsq", while the Note says this function's result is computed by sub-network growth; I would expect the other function to be described as an alternative, since "actual" implies this one is not the real algorithm.
