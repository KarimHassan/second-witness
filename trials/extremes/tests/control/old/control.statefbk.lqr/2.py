import numpy as np
import pytest
import control
from control.statefbk import lqr


def assert_same_eigs(actual, expected, tol=1e-7):
    actual = np.asarray(actual)
    assert actual.ndim == 1
    remaining = list(actual)
    assert len(remaining) == len(expected)
    for value in expected:
        i = int(np.argmin([abs(r - value) for r in remaining]))
        assert abs(remaining.pop(i) - value) < tol


def check(result, K_exp, S_exp, E_exp):
    K, S, E = result
    K_exp = np.array(K_exp, dtype=float)
    S_exp = np.array(S_exp, dtype=float)
    assert np.asarray(K).ndim == 2
    assert np.asarray(S).ndim == 2
    assert np.shape(K) == K_exp.shape
    assert np.shape(S) == S_exp.shape
    np.testing.assert_allclose(K, K_exp, atol=1e-8)
    np.testing.assert_allclose(S, S_exp, atol=1e-8)
    assert_same_eigs(E, E_exp)


def test_scalar_integrator():
    # 0 = -S^2 + 1 -> S = 1; K = S = 1; E = 0 - 1 = -1
    check(lqr([[0]], [[1]], [[1]], [[1]]), [[1]], [[1]], [-1])


def test_scalar_non_unit_weights():
    # 0 = 2*1*S - S^2*2^2/4 + 3 -> S^2 - 2S - 3 = 0 -> S = 3
    # K = 2*3/4 = 1.5; E = 1 - 2*1.5 = -2
    check(lqr([[1]], [[2]], [[3]], [[4]]), [[1.5]], [[3]], [-2])


def test_scalar_cross_weight():
    # 0 = 2S - (S+1)^2 + 5 -> S^2 = 4 -> S = 2
    # K = (S + N)/R = 3; E = 1 - 3 = -2
    check(lqr([[1]], [[1]], [[5]], [[1]], [[1]]), [[3]], [[2]], [-2])


def test_double_integrator():
    # S = [[sqrt(3), 1], [1, sqrt(3)]]; K = B'S = [1, sqrt(3)]
    # E: s^2 + sqrt(3) s + 1 = 0 -> -sqrt(3)/2 +/- 0.5j
    r3 = np.sqrt(3)
    result = lqr([[0, 1], [0, 0]], [[0], [1]], np.eye(2), [[1]])
    check(result, [[1, r3]], [[r3, 1], [1, r3]],
          [-r3 / 2 + 0.5j, -r3 / 2 - 0.5j])


def test_decoupled_two_inputs():
    # channel 1: a=0, q=4, r=1: S = 2, K = 2, E = -2
    # channel 2: a=1, q=3, r=1: S^2 - 2S - 3 = 0 -> S = 3, K = 3, E = -2
    result = lqr(np.diag([0, 1]), np.eye(2), np.diag([4, 3]), np.eye(2))
    check(result, np.diag([2, 3]), np.diag([2, 3]), [-2, -2])


def test_mimo_cross_weight_satisfies_optimality_conditions():
    A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -2.0, 0.5]])
    B = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Q = np.diag([3.0, 2.0, 1.0])
    R = np.array([[2.0, 0.5], [0.5, 1.0]])
    N = np.array([[0.2, 0.0], [0.0, 0.1], [0.1, 0.0]])
    K, S, E = lqr(A, B, Q, R, N)
    K, S = np.asarray(K), np.asarray(S)
    assert K.shape == (2, 3)
    assert S.shape == (3, 3)
    np.testing.assert_allclose(S, S.T, atol=1e-8)
    # stabilizing solution of a positive definite cost is positive definite
    assert np.all(np.linalg.eigvalsh(S) > 0)
    # K = R^-1 (B'S + N')
    np.testing.assert_allclose(K, np.linalg.solve(R, B.T @ S + N.T), atol=1e-8)
    # A'S + SA - (SB + N) R^-1 (B'S + N') + Q = 0
    residual = A.T @ S + S @ A - (S @ B + N) @ K + Q
    np.testing.assert_allclose(residual, np.zeros((3, 3)), atol=1e-7)
    assert_same_eigs(E, np.linalg.eigvals(A - B @ K))
    assert np.all(np.real(E) < 0)


def test_state_space_system_three_arguments():
    # same numbers as the scalar case a=1, b=2: S = 3, K = 1.5, E = -2
    sys = control.ss([[1]], [[2]], [[1]], [[0]])
    check(lqr(sys, [[3]], [[4]]), [[1.5]], [[3]], [-2])


def test_state_space_system_cross_weight():
    # S = 2, K = 3, E = -2 (see scalar cross weight case)
    sys = control.ss([[1]], [[1]], [[1]], [[0]])
    check(lqr(sys, [[5]], [[1]], [[1]]), [[3]], [[2]], [-2])


def test_discrete_system_uses_dlqr():
    # S = S - S^2/(1+S) + 1 -> S^2 - S - 1 = 0 -> S = (1+sqrt(5))/2
    # K = S/(1+S) = 1/S; E = 1 - K
    S = (1 + np.sqrt(5)) / 2
    K = 1 / S
    sys = control.ss([[1]], [[1]], [[1]], [[0]], True)
    check(lqr(sys, [[1]], [[1]]), [[K]], [[S]], [1 - K])


def test_discrete_system_cross_weight():
    # S = S - (S+1)^2/(1+S) + 2 -> S + 1 = 2 -> S = 1
    # K = (S+1)/(1+S) = 1; E = 1 - 1 = 0
    sys = control.ss([[1]], [[1]], [[1]], [[0]], True)
    check(lqr(sys, [[2]], [[1]], [[1]]), [[1]], [[1]], [0])


def test_method_scipy():
    # S = 3, K = 1.5, E = -2
    check(lqr([[1]], [[2]], [[3]], [[4]], method='scipy'),
          [[1.5]], [[3]], [-2])


def test_method_slycot():
    pytest.importorskip("slycot")
    # S = 3, K = 1.5, E = -2
    check(lqr([[1]], [[2]], [[3]], [[4]], method='slycot'),
          [[1.5]], [[3]], [-2])


def test_integral_action():
    # states [x, z]: x' = u, z' = +/-x, so z is "position", x is "velocity"
    # q_z = 4, q_x = 5, r = 1:
    # |K_z| = sqrt(4) = 2; K_x = sqrt(5 + 2*2) = 3
    # S_xx = 3; |S_xz| = 2; S_zz = 2*3 = 6
    # E: s^2 + 3s + 2 = 0 -> -1, -2
    K, S, E = lqr([[0]], [[1]], np.diag([5, 4]), [[1]],
                  integral_action=np.array([[1.0]]))
    assert np.shape(K) == (1, 2)
    assert np.shape(S) == (2, 2)
    np.testing.assert_allclose(np.abs(K), [[3, 2]], atol=1e-8)
    np.testing.assert_allclose(np.abs(S), [[3, 2], [2, 6]], atol=1e-8)
    assert_same_eigs(E, [-1, -2])

# NOT SETTLED: with integral_action=C, is the integrator error C x or -C x (this flips the sign of the integral gains and of the cross terms in S)?
