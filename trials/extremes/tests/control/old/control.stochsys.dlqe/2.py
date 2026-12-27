import numpy as np
import pytest

from control.stochsys import dlqe

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def _mimo_system():
    A = np.array([[1.1, 0.2, 0.0],
                  [0.0, 0.7, 0.3],
                  [0.1, 0.0, 0.5]])
    G = np.array([[1.0, 0.0],
                  [0.5, 1.0],
                  [0.0, 2.0]])
    C = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0]])
    QN = np.array([[2.0, 0.3],
                   [0.3, 1.0]])
    RN = np.array([[1.0, 0.2],
                   [0.2, 0.5]])
    return A, G, C, QN, RN


def _iterate_riccati(A, G, C, QN, RN, steps=3000):
    # Kalman one-step prediction covariance recursion:
    # P+ = A P A' - A P C' (C P C' + R)^-1 C P A' + G Q G'
    P = np.eye(A.shape[0])
    for _ in range(steps):
        S = C @ P @ C.T + RN
        APC = A @ P @ C.T
        P = A @ P @ A.T - APC @ np.linalg.solve(S, APC.T) + G @ QN @ G.T
        P = (P + P.T) / 2
    return P


def _error_covariance(A, G, C, QN, RN, L, steps=3000):
    # e[n+1] = (A - L C) e[n] + G w[n] - L v[n]
    # S+ = (A - L C) S (A - L C)' + G Q G' + L R L'
    F = A - L @ C
    W = G @ QN @ G.T + L @ RN @ L.T
    S = np.zeros_like(A)
    for _ in range(steps):
        S = F @ S @ F.T + W
    return S


def test_scalar_golden_ratio():
    L, P, E = dlqe([[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]])
    # P = P - P^2/(P+1) + 1  ->  P^2 - P - 1 = 0  ->  P = phi = 1.618034
    np.testing.assert_allclose(P, [[PHI]], rtol=1e-8)
    # L = A P C'/(C P C' + R) = phi/(phi+1) = 1/phi = 0.618034
    np.testing.assert_allclose(L, [[1.0 / PHI]], rtol=1e-8)
    # E = A - L C = 1 - 0.618034 = 0.381966
    np.testing.assert_allclose(E, [1.0 - 1.0 / PHI], rtol=1e-8)


def test_scalar_unstable_plant():
    L, P, E = dlqe([[2.0]], [[1.0]], [[1.0]], [[0.8]], [[1.0]])
    # P = 4: 4*4 - (2*4)^2/(4+1) + 0.8 = 16 - 12.8 + 0.8 = 4
    np.testing.assert_allclose(P, [[4.0]], rtol=1e-8)
    # L = 2*4*1/(4+1) = 1.6
    np.testing.assert_allclose(L, [[1.6]], rtol=1e-8)
    # E = 2 - 1.6 = 0.4
    np.testing.assert_allclose(E, [0.4], rtol=1e-8)


def test_scalar_non_unit_g_c_r():
    L, P, E = dlqe([[0.5]], [[2.0]], [[3.0]], [[0.4875]], [[2.0]])
    # P = 2: 0.25*2 - (0.5*2*3)^2/(9*2+2) + 4*0.4875
    #      = 0.5 - 9/20 + 1.95 = 2
    np.testing.assert_allclose(P, [[2.0]], rtol=1e-8)
    # L = 0.5*2*3/(9*2+2) = 3/20 = 0.15
    np.testing.assert_allclose(L, [[0.15]], rtol=1e-8)
    # E = 0.5 - 0.15*3 = 0.05
    np.testing.assert_allclose(E, [0.05], rtol=1e-8)


def test_decoupled_two_state():
    A = np.diag([2.0, 0.5])
    G = np.diag([1.0, 2.0])
    C = np.diag([1.0, 3.0])
    QN = np.diag([0.8, 0.4875])
    RN = np.diag([1.0, 2.0])
    L, P, E = dlqe(A, G, C, QN, RN)
    # each channel is one of the scalar cases above
    np.testing.assert_allclose(P, np.diag([4.0, 2.0]), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(L, np.diag([1.6, 0.15]), rtol=1e-8, atol=1e-10)
    # eigenvalues: 2 - 1.6 = 0.4 and 0.5 - 0.45 = 0.05
    np.testing.assert_allclose(np.sort(E.real), [0.05, 0.4], rtol=1e-8)
    np.testing.assert_allclose(E.imag, [0.0, 0.0], atol=1e-10)


def test_output_dimensions():
    A, G, C, QN, RN = _mimo_system()
    L, P, E = dlqe(A, G, C, QN, RN)
    # n = 3 states, p = 2 outputs
    assert L.shape == (3, 2)
    assert P.shape == (3, 3)
    assert E.shape == (3,)


def test_mimo_covariance_matches_recursion():
    A, G, C, QN, RN = _mimo_system()
    _, P, _ = dlqe(A, G, C, QN, RN)
    np.testing.assert_allclose(P, _iterate_riccati(A, G, C, QN, RN),
                               rtol=1e-7, atol=1e-9)


def test_mimo_covariance_symmetric_positive_semidefinite():
    A, G, C, QN, RN = _mimo_system()
    _, P, _ = dlqe(A, G, C, QN, RN)
    np.testing.assert_allclose(P, P.T, atol=1e-9)
    assert np.min(np.linalg.eigvalsh((P + P.T) / 2)) >= -1e-9


def test_mimo_gain_is_predictor_gain():
    A, G, C, QN, RN = _mimo_system()
    L, _, _ = dlqe(A, G, C, QN, RN)
    P = _iterate_riccati(A, G, C, QN, RN)
    # x_e[n+1] = A x_e + L (y - C x_e)  ->  L = A P C' (C P C' + R)^-1
    expected = A @ P @ C.T @ np.linalg.inv(C @ P @ C.T + RN)
    np.testing.assert_allclose(L, expected, rtol=1e-7, atol=1e-9)


def test_mimo_poles_are_eig_a_minus_lc_and_stable():
    A, G, C, QN, RN = _mimo_system()
    L, _, E = dlqe(A, G, C, QN, RN)
    expected = np.linalg.eigvals(A - L @ C)
    np.testing.assert_allclose(np.sort_complex(E), np.sort_complex(expected),
                               rtol=1e-7, atol=1e-9)
    assert np.all(np.abs(E) < 1.0)


def test_gain_minimizes_mean_squared_error():
    A, G, C, QN, RN = _mimo_system()
    L, P, _ = dlqe(A, G, C, QN, RN)
    best = _error_covariance(A, G, C, QN, RN, L)
    np.testing.assert_allclose(best, P, rtol=1e-7, atol=1e-9)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            for delta in (-0.02, 0.02):
                other = L.copy()
                other[i, j] += delta
                S = _error_covariance(A, G, C, QN, RN, other)
                assert np.trace(S) > np.trace(best)


def test_scipy_method():
    L, P, E = dlqe([[2.0]], [[1.0]], [[1.0]], [[0.8]], [[1.0]],
                   method='scipy')
    # same arithmetic as the unstable scalar case: P=4, L=1.6, E=0.4
    np.testing.assert_allclose(P, [[4.0]], rtol=1e-8)
    np.testing.assert_allclose(L, [[1.6]], rtol=1e-8)
    np.testing.assert_allclose(E, [0.4], rtol=1e-8)


def test_slycot_method():
    pytest.importorskip('slycot')
    L, P, E = dlqe([[2.0]], [[1.0]], [[1.0]], [[0.8]], [[1.0]],
                   method='slycot')
    # same arithmetic as the unstable scalar case: P=4, L=1.6, E=0.4
    np.testing.assert_allclose(P, [[4.0]], rtol=1e-8)
    np.testing.assert_allclose(L, [[1.6]], rtol=1e-8)
    np.testing.assert_allclose(E, [0.4], rtol=1e-8)


def test_symmetric_kwargs_accepted():
    A, G, C, QN, RN = _mimo_system()
    L, P, E = dlqe(A, G, C, QN, RN, symmetric_kwargs={'atol': 1e-10})
    expected_P = _iterate_riccati(A, G, C, QN, RN)
    np.testing.assert_allclose(P, expected_P, rtol=1e-7, atol=1e-9)


# LOOKS WRONG: P is said to solve A P + P A^T - (P C^T + G N) R^-1 (C P + N^T G^T) + G Q G^T = 0; expected the discrete equation P = A P A^T - (A P C^T + G N)(C P C^T + R)^-1 (C P A^T + N^T G^T) + G Q G^T, since the stated one is continuous-time.
# LOOKS WRONG: the example calls dlqe(A, G, C, QN, RN, NN) while NN is documented as "not yet supported"; expected the example to be removed or NN to be supported, since the two statements contradict each other.
