import numpy as np
import pytest

from skrf.network import innerconnect_s_lstsq

# Connecting ports k and l imposes a_k = b_l and a_l = b_k.
# With i = internal ports (k, l), e = external ports, P = [[0, 1], [1, 0]]:
#   b_e = See a_e + Sei a_i
#   P a_i = Sie a_e + Sii a_i   ->   (P - Sii) a_i = Sie a_e
#   AEE = See + Sei (P - Sii)^-1 Sie


def _expected_regular(A, k, l):
    ext = [p for p in range(A.shape[1]) if p not in (k, l)]
    P = np.array([[0, 1], [1, 0]])
    out = []
    for S in A:
        x = np.linalg.solve(P - S[np.ix_([k, l], [k, l])], S[np.ix_([k, l], ext)])
        out.append(S[np.ix_(ext, ext)] + S[np.ix_(ext, [k, l])] @ x)
    return np.array(out)


def _random_s(f, n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(f, n, n)) + 1j * rng.normal(size=(f, n, n))
    # spectral norm 0.8 keeps P - Sii well conditioned
    return np.array([0.8 * S / np.linalg.norm(S, 2) for S in A])


def test_hand_computed_three_port():
    A = np.array([[[0.1, 0.6, 0.7],
                   [0.3, 0.5, 0.0],
                   [0.4, 0.0, 0.2]]], dtype=complex)
    # P - Sii = [[-0.5, 1], [1, -0.2]], det = 0.1 - 1 = -0.9
    # inverse = [[2/9, 10/9], [10/9, 5/9]]
    # x = inverse @ [0.3, 0.4] = [4.6/9, 5/9]
    # AEE = 0.1 + 0.6*4.6/9 + 0.7*5/9 = 0.1 + 6.26/9 = 7.16/9
    result = innerconnect_s_lstsq(A, 1, 2)
    assert result.shape == (1, 1, 1)
    np.testing.assert_allclose(result, [[[7.16 / 9]]], atol=1e-12)


@pytest.mark.parametrize("n,k,l", [(3, 0, 1), (4, 1, 2), (4, 0, 3), (5, 3, 1), (6, 2, 5)])
def test_matches_connection_equations(n, k, l):
    A = _random_s(4, n, seed=n * 100 + k * 10 + l)
    # expected: See + Sei (P - Sii)^-1 Sie, per frequency
    expected = _expected_regular(A, k, l)
    result = innerconnect_s_lstsq(A, k, l)
    assert result.shape == (4, n - 2, n - 2)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_port_order_of_k_and_l_is_irrelevant():
    A = _random_s(3, 5, seed=7)
    # a_k = b_l and a_l = b_k is symmetric in k and l
    np.testing.assert_allclose(
        innerconnect_s_lstsq(A, 1, 3), innerconnect_s_lstsq(A, 3, 1), atol=1e-10
    )


def test_cascade_of_two_matched_lines():
    t1, t2 = 0.5j, 0.8
    A = np.zeros((1, 4, 4), dtype=complex)
    A[0, 0, 1] = A[0, 1, 0] = t1
    A[0, 2, 3] = A[0, 3, 2] = t2
    # transmission = t1 * t2 = 0.4j, no reflection
    expected = np.array([[[0, 0.4j], [0.4j, 0]]])
    np.testing.assert_allclose(innerconnect_s_lstsq(A, 1, 2), expected, atol=1e-12)


def test_singular_ideal_tee_with_two_ports_joined():
    A = np.array([[[-1, 2, 2],
                   [2, -1, 2],
                   [2, 2, -1]]], dtype=complex) / 3
    # P - Sii = [[1/3, 1/3], [1/3, 1/3]] is singular
    # (P - Sii) x = [2/3, 2/3] is consistent, e.g. x = [1, 1]
    # the null vector [1, -1] does not couple out since Sei = [2/3, 2/3]
    # AEE = -1/3 + 2/3 + 2/3 = 1 (open circuit)
    np.testing.assert_allclose(innerconnect_s_lstsq(A, 1, 2), [[[1]]], atol=1e-10)


def test_singular_but_consistent_coupled_case():
    A = np.array([[[0.1, 0.4, -0.4],
                   [0.3, 0.5, 0.5],
                   [-0.3, 0.5, 0.5]]], dtype=complex)
    # P - Sii = [[-0.5, 0.5], [0.5, -0.5]] is singular
    # (P - Sii) x = [0.3, -0.3] gives x = [-0.3, 0.3] + c*[1, 1]
    # Sei @ x = 0.4*(-0.3) - 0.4*0.3 = -0.24, independent of c
    # AEE = 0.1 - 0.24 = -0.14
    np.testing.assert_allclose(innerconnect_s_lstsq(A, 1, 2), [[[-0.14]]], atol=1e-10)


def test_singular_decoupled_thru_leaves_external_ports_unchanged():
    A = np.zeros((1, 4, 4), dtype=complex)
    See = np.array([[0.2, 0.3j], [0.4, -0.1]])
    A[0, :2, :2] = See
    A[0, 2, 3] = A[0, 3, 2] = 1
    # P - Sii = 0, Sie = 0 and Sei = 0, so AEE = See
    np.testing.assert_allclose(innerconnect_s_lstsq(A, 2, 3), See[None], atol=1e-12)


def test_mixed_singular_and_regular_frequencies():
    tee = np.array([[-1, 2, 2], [2, -1, 2], [2, 2, -1]], dtype=complex) / 3
    matched = np.zeros((3, 3), dtype=complex)
    matched[0, 0] = 0.25
    A = np.array([tee, matched, tee])
    # tee: AEE = 1 (see the ideal tee test); matched: Sie = 0, so AEE = 0.25
    expected = np.array([[[1]], [[0.25]], [[1]]])
    np.testing.assert_allclose(innerconnect_s_lstsq(A, 1, 2), expected, atol=1e-10)


# NOT SETTLED: when P - Sii is singular and the system is inconsistent, or its null space couples to the external ports, which least-squares solution (for example minimum-norm) and what singular-value cutoff define AEE?
