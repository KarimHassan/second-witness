import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from control.stochsys import dlqe


def _assert_same_eigenvalues(actual, expected, tol=1e-7):
    actual = np.asarray(actual)
    remaining = list(np.asarray(expected))
    assert actual.shape == (len(remaining),)
    for value in actual:
        distances = [abs(value - other) for other in remaining]
        index = int(np.argmin(distances))
        assert distances[index] < tol
        remaining.pop(index)


def _mimo_system():
    A = np.array([[1.1, 0.2, 0.0],
                  [0.0, 0.7, 0.3],
                  [0.1, 0.0, 0.5]])
    G = np.array([[1.0, 0.0],
                  [0.5, 1.0],
                  [0.0, 2.0]])
    C = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 1.0]])
    Q = np.array([[2.0, 0.3],
                  [0.3, 1.0]])
    R = np.array([[1.0, 0.2],
                  [0.2, 0.5]])
    return A, G, C, Q, R


def test_scalar_stable_system():
    L, P, E = dlqe([[0.5]], [[1.0]], [[1.0]], [[1.0]], [[1.0]])
    # P = 0.25 P - 0.25 P^2/(P+1) + 1  ->  P^2 - 0.25 P - 1 = 0
    p = (0.25 + np.sqrt(0.0625 + 4.0)) / 2.0
    # L = A P C / (C P C + R) = 0.5 p / (p + 1)
    l = 0.5 * p / (p + 1.0)
    np.testing.assert_allclose(P, [[p]], rtol=1e-9)
    np.testing.assert_allclose(L, [[l]], rtol=1e-9)
    # E = A - L C = 0.5 - l
    _assert_same_eigenvalues(E, [0.5 - l])


def test_scalar_unstable_system_with_non_unit_G_and_C():
    L, P, E = dlqe([[1.2]], [[2.0]], [[3.0]], [[0.5]], [[2.0]])
    # G Q G = 2*0.5*2 = 2
    # P = 1.44*2*P/(9P+2) + 2  ->  9 P^2 - 18.88 P - 4 = 0, positive root
    p = (18.88 + np.sqrt(18.88**2 + 4 * 9 * 4)) / 18.0
    # L = A P C / (C P C + R) = 3.6 p / (9p + 2)
    l = 3.6 * p / (9.0 * p + 2.0)
    np.testing.assert_allclose(P, [[p]], rtol=1e-9)
    np.testing.assert_allclose(L, [[l]], rtol=1e-9)
    # E = A - L C = 1.2 - 3 l
    _assert_same_eigenvalues(E, [1.2 - 3.0 * l])


def test_zero_dynamics_with_rectangular_G():
    L, P, E = dlqe(np.zeros((2, 2)), [[1.0], [2.0]], [[1.0, 0.0]],
                   [[3.0]], [[1.0]])
    # A = 0, so P = G Q G^T = 3*[[1, 2], [2, 4]]
    np.testing.assert_allclose(P, [[3.0, 6.0], [6.0, 12.0]], atol=1e-9)
    # L = A P C^T (...)^-1 = 0
    np.testing.assert_allclose(L, np.zeros((2, 1)), atol=1e-9)
    # eig(A - L C) = eig(0) = 0, 0
    _assert_same_eigenvalues(E, [0.0, 0.0])


def test_shift_system_uses_predictor_form_gain():
    L, P, E = dlqe([[0.0, 1.0], [0.0, 0.0]], np.eye(2), [[0.0, 1.0]],
                   np.eye(2), [[1.0]])
    # P = diag(1 + Pf22, 1), Pf22 = 1 - 1*1/(1+1) = 0.5
    np.testing.assert_allclose(P, np.diag([1.5, 1.0]), atol=1e-9)
    # L = A P C^T / (P22 + 1) = [1, 0]^T / 2
    np.testing.assert_allclose(L, [[0.5], [0.0]], atol=1e-9)
    # A - L C = [[0, 0.5], [0, 0]], both eigenvalues 0
    _assert_same_eigenvalues(E, [0.0, 0.0])


def test_mimo_P_solves_discrete_riccati_equation():
    A, G, C, Q, R = _mimo_system()
    L, P, E = dlqe(A, G, C, Q, R)
    S = C @ P @ C.T + R
    # P = A P A^T - A P C^T S^-1 C P A^T + G Q G^T
    rhs = (A @ P @ A.T
           - A @ P @ C.T @ np.linalg.solve(S, C @ P @ A.T)
           + G @ Q @ G.T)
    np.testing.assert_allclose(P, rhs, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(P, P.T, atol=1e-8)
    assert np.min(np.linalg.eigvalsh((P + P.T) / 2)) > -1e-8


def test_mimo_gain_and_poles():
    A, G, C, Q, R = _mimo_system()
    L, P, E = dlqe(A, G, C, Q, R)
    # L = A P C^T (C P C^T + R)^-1
    expected_L = np.linalg.solve(C @ P @ C.T + R, C @ P @ A.T).T
    np.testing.assert_allclose(L, expected_L, rtol=1e-8, atol=1e-8)
    _assert_same_eigenvalues(E, np.linalg.eigvals(A - L @ C))
    # a stationary optimal estimator has stable error dynamics
    assert np.all(np.abs(E) < 1.0)


def test_gain_minimizes_stationary_error_variance():
    A, G, C, Q, R = _mimo_system()
    L, P, _ = dlqe(A, G, C, Q, R)

    def error_covariance(gain):
        # e[n+1] = (A - L C) e[n] + G w[n] - L v[n]
        return solve_discrete_lyapunov(
            A - gain @ C, G @ Q @ G.T + gain @ R @ gain.T)

    np.testing.assert_allclose(error_covariance(L), P, rtol=1e-8, atol=1e-8)
    best = np.trace(error_covariance(L))
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            for step in (-0.01, 0.01):
                perturbed = np.array(L, dtype=float)
                perturbed[i, j] += step
                assert np.trace(error_covariance(perturbed)) > best


def test_output_shapes():
    A, G, C, Q, R = _mimo_system()
    L, P, E = dlqe(A, G, C, Q, R)
    # n = 3 states, p = 2 outputs
    assert np.shape(L) == (3, 2)
    assert np.shape(P) == (3, 3)
    assert np.shape(E) == (3,)


def test_scipy_method_matches_hand_value():
    L, P, E = dlqe([[0.5]], [[1.0]], [[1.0]], [[1.0]], [[1.0]],
                   method='scipy')
    # P^2 - 0.25 P - 1 = 0
    p = (0.25 + np.sqrt(4.0625)) / 2.0
    np.testing.assert_allclose(P, [[p]], rtol=1e-9)
    # L = 0.5 p/(p+1)
    np.testing.assert_allclose(L, [[0.5 * p / (p + 1.0)]], rtol=1e-9)
    # E = 0.5/(p+1)
    _assert_same_eigenvalues(E, [0.5 / (p + 1.0)])


def test_slycot_method_matches_scipy_method():
    pytest.importorskip("slycot")
    A, G, C, Q, R = _mimo_system()
    L1, P1, E1 = dlqe(A, G, C, Q, R, method='slycot')
    L2, P2, E2 = dlqe(A, G, C, Q, R, method='scipy')
    np.testing.assert_allclose(L1, L2, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(P1, P2, rtol=1e-7, atol=1e-8)
    _assert_same_eigenvalues(E1, E2)


def test_symmetric_kwargs_accepted_for_symmetric_covariances():
    A, G, C, Q, R = _mimo_system()
    expected = dlqe(A, G, C, Q, R)
    actual = dlqe(A, G, C, Q, R, symmetric_kwargs={'atol': 1e-10})
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-10)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-10)
    _assert_same_eigenvalues(actual[2], expected[2])


# LOOKS WRONG: P is said to solve A P + P A^T - (P C^T + G N) R^{-1} (C P + N^T G^T) + G Q G^T = 0, but a discrete-time filter should use P = A P A^T - A P C^T (C P C^T + R)^{-1} C P A^T + G Q G^T (with N = 0), because the documented one is the continuous-time equation.
# LOOKS WRONG: the example `dlqe(A, G, C, QN, RN, NN)` passes NN, but the parameter list says NN is "not yet supported", so the example should be removed or marked as unsupported.
# LOOKS WRONG: the summary line reads `dlqe(A, G, C, QN, RN, [, N])`, but it should read `dlqe(A, G, C, QN, RN[, NN])`, because the argument is called NN elsewhere and there is a stray comma.
