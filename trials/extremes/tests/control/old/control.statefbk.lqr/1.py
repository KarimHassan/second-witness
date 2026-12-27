import numpy as np
import pytest
import control
from control.statefbk import lqr

RTOL = 1e-8
ATOL = 1e-8


def check(actual, expected):
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=RTOL, atol=ATOL)


def double_integrator():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    return A, B


def test_scalar_unstable_plant():
    K, S, E = lqr([[1.0]], [[1.0]], [[3.0]], [[1.0]])
    # ARE: 2S - S^2 + 3 = 0 -> S = 3 (positive root)
    check(S, [[3.0]])
    # K = R^-1 B' S = 3
    check(K, [[3.0]])
    # E = A - BK = 1 - 3 = -2
    check(E, [-2.0])


def test_scalar_non_unit_B_and_R():
    K, S, E = lqr([[1.0]], [[2.0]], [[8.0]], [[4.0]])
    # ARE: 2S - (2S)^2/4 + 8 = 0 -> S^2 - 2S - 8 = 0 -> S = 4
    check(S, [[4.0]])
    # K = B S / R = 2*4/4 = 2
    check(K, [[2.0]])
    # E = 1 - 2*2 = -3
    check(E, [-3.0])


def test_scalar_cross_weight():
    K, S, E = lqr([[0.0]], [[1.0]], [[4.0]], [[1.0]], [[1.0]])
    # ARE: -(S + N)^2/R + Q = 0 -> (S + 1)^2 = 4 -> S = 1
    check(S, [[1.0]])
    # K = R^-1 (B' S + N') = 1 + 1 = 2
    check(K, [[2.0]])
    # E = 0 - 2 = -2
    check(E, [-2.0])


def test_double_integrator_identity_weights():
    A, B = double_integrator()
    K, S, E = lqr(A, B, np.eye(2), [[1.0]])
    r3 = np.sqrt(3.0)
    # ARE entries: 1 - s12^2 = 0 -> s12 = 1
    # 2 s12 + 1 - s22^2 = 0 -> s22 = sqrt(3)
    # s11 - s12 s22 = 0 -> s11 = sqrt(3)
    check(S, [[r3, 1.0], [1.0, r3]])
    # K = [s12, s22] = [1, sqrt(3)]
    check(K, [[1.0, r3]])
    # char. polynomial of A - BK: s^2 + sqrt(3) s + 1
    check(np.poly(E), [1.0, r3, 1.0])


def test_return_shapes_two_states_one_input():
    A, B = double_integrator()
    K, S, E = lqr(A, B, np.eye(2), [[1.0]])
    assert np.asarray(K).shape == (1, 2)
    assert np.asarray(S).shape == (2, 2)
    assert np.asarray(E).shape == (2,)


def test_decoupled_two_inputs():
    A = np.diag([1.0, 0.0])
    B = np.eye(2)
    Q = np.diag([3.0, 4.0])
    R = np.eye(2)
    K, S, E = lqr(A, B, Q, R)
    # channel 1: 2s - s^2 + 3 = 0 -> s = 3, eigenvalue 1 - 3 = -2
    # channel 2: -s^2 + 4 = 0 -> s = 2, eigenvalue 0 - 2 = -2
    check(S, np.diag([3.0, 2.0]))
    check(K, np.diag([3.0, 2.0]))
    check(np.sort(np.real(E)), [-2.0, -2.0])


def test_general_mimo_satisfies_riccati_with_cross_weight():
    A = np.array([[0.5, 1.0, 0.0],
                  [0.0, -1.0, 2.0],
                  [1.0, 0.0, 0.3]])
    B = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    Q = np.diag([2.0, 3.0, 4.0])
    R = np.array([[2.0, 0.5], [0.5, 1.0]])
    N = np.array([[0.2, 0.0], [0.0, 0.1], [0.1, 0.2]])
    K, S, E = lqr(A, B, Q, R, N)
    K, S = np.asarray(K), np.asarray(S)
    gain = np.linalg.solve(R, B.T @ S + N.T)
    check(K, gain)
    residual = A.T @ S + S @ A - (S @ B + N) @ gain + Q
    np.testing.assert_allclose(residual, np.zeros((3, 3)), atol=1e-7)
    check(S, S.T)
    assert np.all(np.linalg.eigvalsh(S) > 0)
    assert np.all(np.real(E) < 0)
    np.testing.assert_allclose(
        np.poly(E), np.poly(A - B @ K), rtol=1e-7, atol=1e-7)


def test_continuous_sys_argument():
    sys = control.ss([[1.0]], [[1.0]], [[1.0]], [[0.0]])
    K, S, E = lqr(sys, [[3.0]], [[1.0]])
    # 2S - S^2 + 3 = 0 -> S = 3, K = 3, E = 1 - 3 = -2
    check(S, [[3.0]])
    check(K, [[3.0]])
    check(E, [-2.0])


def test_continuous_sys_argument_with_cross_weight():
    sys = control.ss([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    K, S, E = lqr(sys, [[4.0]], [[1.0]], [[1.0]])
    # (S + 1)^2 = 4 -> S = 1, K = 2, E = -2
    check(S, [[1.0]])
    check(K, [[2.0]])
    check(E, [-2.0])


def test_discrete_sys_uses_discrete_design():
    sys = control.ss([[1.0]], [[1.0]], [[1.0]], [[0.0]], True)
    K, S, E = lqr(sys, [[1.0]], [[1.0]])
    # DARE: S = 1 + S - S^2/(1 + S) -> S^2 - S - 1 = 0
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    check(S, [[phi]])
    # K = S/(1 + S) = 1/phi
    check(K, [[1.0 / phi]])
    # E = 1 - 1/phi
    check(E, [1.0 - 1.0 / phi])


def test_integral_action():
    # plant x' = u, integrator z' = C x = x, augmented state [x, z]
    Q = np.diag([5.0, 4.0])
    K, S, E = lqr([[0.0]], [[1.0]], Q, [[1.0]],
                  integral_action=np.array([[1.0]]))
    # ARE for S = [[p, q], [q, w]]:
    #   z,z: 4 - q^2 = 0 -> q = 2
    #   x,x: 2q + 5 - p^2 = 0 -> p = 3
    #   x,z: w - p q = 0 -> w = 6
    check(S, [[3.0, 2.0], [2.0, 6.0]])
    # K = [p, q] = [3, 2]
    check(K, [[3.0, 2.0]])
    # s^2 + 3s + 2 = 0 -> s = -2, -1
    check(np.sort(np.real(E)), [-2.0, -1.0])


def test_method_scipy():
    K, S, E = lqr([[1.0]], [[1.0]], [[3.0]], [[1.0]], method='scipy')
    # 2S - S^2 + 3 = 0 -> S = 3, K = 3, E = -2
    check(S, [[3.0]])
    check(K, [[3.0]])
    check(E, [-2.0])


def test_method_slycot():
    pytest.importorskip("slycot")
    K, S, E = lqr([[1.0]], [[1.0]], [[3.0]], [[1.0]], method='slycot')
    # 2S - S^2 + 3 = 0 -> S = 3, K = 3, E = -2
    check(S, [[3.0]])
    check(K, [[3.0]])
    check(E, [-2.0])


# NOT SETTLED: with integral_action and a cross weight, must N have rows for the integrator states as well as the plant states, or only for the plant states?
