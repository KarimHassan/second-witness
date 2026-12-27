import numpy as np
import pytest
import control as ct
from control.statefbk import lqr

SQ3 = np.sqrt(3.0)

# Double integrator with Q = I, R = 1.
# Riccati equations for S = [[s1, s2], [s2, s3]]:
#   1 - s2^2 = 0            -> s2 = 1
#   s1 - s2*s3 = 0          -> s1 = s3
#   2*s2 - s3^2 + 1 = 0     -> s3 = sqrt(3)
# K = R^-1 B' S = [s2, s3] = [1, sqrt(3)]
# E: roots of l^2 + sqrt(3)*l + 1 = 0 -> (-sqrt(3) +/- 1j)/2
DI_A = np.array([[0.0, 1.0], [0.0, 0.0]])
DI_B = np.array([[0.0], [1.0]])
DI_K = np.array([[1.0, SQ3]])
DI_S = np.array([[SQ3, 1.0], [1.0, SQ3]])
DI_E = np.array([(-SQ3 - 1j) / 2, (-SQ3 + 1j) / 2])


def by_imag(values):
    values = np.asarray(values, dtype=complex)
    return values[np.argsort(values.imag)]


def check(result, K, S, E, rtol=1e-8):
    got_K, got_S, got_E = result
    assert np.shape(got_K) == np.shape(K)
    assert np.shape(got_S) == np.shape(S)
    assert np.shape(got_E) == np.shape(E)
    np.testing.assert_allclose(got_K, K, rtol=rtol)
    np.testing.assert_allclose(got_S, S, rtol=rtol)
    np.testing.assert_allclose(by_imag(got_E), by_imag(E), rtol=rtol)


def test_double_integrator_from_matrices():
    check(lqr(DI_A, DI_B, np.eye(2), np.eye(1)), DI_K, DI_S, DI_E)


def test_double_integrator_from_state_space():
    sys = ct.ss(DI_A, DI_B, np.eye(2), np.zeros((2, 1)))
    check(lqr(sys, np.eye(2), np.eye(1)), DI_K, DI_S, DI_E)


def test_scipy_method():
    check(lqr(DI_A, DI_B, np.eye(2), np.eye(1), method='scipy'),
          DI_K, DI_S, DI_E)


def test_scalar_unstable_plant():
    # 2*S - S^2 + 3 = 0 -> S = 3; K = 3; E = 1 - 3 = -2
    check(lqr([[1.0]], [[1.0]], [[3.0]], [[1.0]]),
          [[3.0]], [[3.0]], [-2.0])


def test_scalar_cross_weight():
    # 2*S - (S + 1)^2 + 5 = 0 -> S^2 = 4 -> S = 2
    # K = (S + N)/R = 3; E = 1 - 3 = -2
    check(lqr([[1.0]], [[1.0]], [[5.0]], [[1.0]], [[1.0]]),
          [[3.0]], [[2.0]], [-2.0])


def test_state_space_cross_weight():
    # same numbers as the scalar cross-weight case: S = 2, K = 3, E = -2
    sys = ct.ss([[1.0]], [[1.0]], [[1.0]], [[0.0]])
    check(lqr(sys, [[5.0]], [[1.0]], [[1.0]]),
          [[3.0]], [[2.0]], [-2.0])


def test_two_decoupled_inputs():
    # channel 1: a=1, q=3, r=1: 2S - S^2 + 3 = 0 -> S=3, K=3, E=-2
    # channel 2: a=0, q=8, r=2: -S^2/2 + 8 = 0 -> S=4, K=4/2=2, E=-2
    K, S, E = lqr(np.diag([1.0, 0.0]), np.eye(2),
                  np.diag([3.0, 8.0]), np.diag([1.0, 2.0]))
    np.testing.assert_allclose(K, np.diag([3.0, 2.0]), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(S, np.diag([3.0, 4.0]), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.real(E), [-2.0, -2.0], rtol=1e-6)
    np.testing.assert_allclose(np.imag(E), [0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_cost_in_other_units(scale):
    # Multiplying Q and R by scale multiplies S by scale; K, E are unchanged.
    # S = 3*scale, K = 3, E = -2
    check(lqr([[1.0]], [[1.0]], [[3.0 * scale]], [[scale]]),
          [[3.0]], [[3.0 * scale]], [-2.0], rtol=1e-6)


@pytest.mark.parametrize("c", [1e-6, 1e6])
def test_state_in_other_units(c):
    # x_new = c*x: B -> c*B, Q -> Q/c^2, so K -> K/c and S -> S/c^2
    # K = 3/c, S = 3/c^2 (3e12 or 3e-12), E = -2
    check(lqr([[1.0]], [[c]], [[3.0 / c**2]], [[1.0]]),
          [[3.0 / c]], [[3.0 / c**2]], [-2.0], rtol=1e-6)


@pytest.mark.parametrize("beta", [1e-10, 1e10])
def test_input_in_other_units(beta):
    # u_new = u/beta: B -> beta*B, R -> beta^2*R, so K -> K/beta
    # K = 3/beta, S = 3, E = -2
    check(lqr([[1.0]], [[beta]], [[3.0]], [[beta**2]]),
          [[3.0 / beta]], [[3.0]], [-2.0], rtol=1e-6)


def test_integral_action():
    # plant dx = u, integrator dz = x, Q = I, R = 1, state [x, z].
    # This is the double integrator with its two states in reverse order:
    # K = [sqrt(3), 1], S = [[sqrt(3), 1], [1, sqrt(3)]]
    result = lqr([[0.0]], [[1.0]], np.eye(2), np.eye(1),
                 integral_action=np.array([[1.0]]))
    check(result, [[SQ3, 1.0]], DI_S, DI_E)


def test_discrete_system_uses_dlqr():
    # S = S - S^2/(1 + S) + 1 -> S^2 - S - 1 = 0 -> S = (1 + sqrt(5))/2
    # K = S/(1 + S) = 1/S; E = 1 - K
    S = (1 + np.sqrt(5)) / 2
    sys = ct.ss([[1.0]], [[1.0]], [[1.0]], [[0.0]], True)
    check(lqr(sys, [[1.0]], [[1.0]]), [[1 / S]], [[S]], [1 - 1 / S])


def test_second_call_after_changing_Q_in_place():
    A = np.array([[1.0]])
    B = np.array([[1.0]])
    Q = np.array([[3.0]])
    R = np.array([[1.0]])
    check(lqr(A, B, Q, R), [[3.0]], [[3.0]], [-2.0])
    Q[0, 0] = 8.0
    # 2S - S^2 + 8 = 0 -> S = 4; K = 4; E = -3
    check(lqr(A, B, Q, R), [[4.0]], [[4.0]], [-3.0])


def test_second_call_same_system_new_R():
    sys = ct.ss([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    # a=0: S = sqrt(q*r), K = sqrt(q/r), E = -K
    # q=4, r=1: S=2, K=2
    check(lqr(sys, [[4.0]], [[1.0]]), [[2.0]], [[2.0]], [-2.0])
    # q=4, r=4: S=4, K=1
    check(lqr(sys, [[4.0]], [[4.0]]), [[1.0]], [[4.0]], [-1.0])


def test_second_call_without_integral_action():
    C = np.array([[1.0]])
    check(lqr([[0.0]], [[1.0]], np.eye(2), np.eye(1), integral_action=C),
          [[SQ3, 1.0]], DI_S, DI_E)
    # without the integrator: S = sqrt(1*1) = 1, K = 1, E = -1
    check(lqr([[0.0]], [[1.0]], np.eye(1), np.eye(1)),
          [[1.0]], [[1.0]], [-1.0])


# NOT SETTLED: integral_action with a discrete-time sys has no stated integrator update, so should it be z[k+1] = z[k] + C x[k] or z[k+1] = z[k] + dt C x[k]?
