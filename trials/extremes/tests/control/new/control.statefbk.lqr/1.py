import numpy as np
import pytest
from control import ss
from control.statefbk import lqr


def close(got, expected, rtol=1e-6, atol=0):
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected),
                               rtol=rtol, atol=atol)


def by_imag(values):
    values = np.asarray(values)
    return values[np.argsort(values.imag)]


def double_integrator():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    return A, B


# Double integrator with Q = I, R = 1:
# S = [[s1, s2], [s2, s3]], K = [s2, s3]
# 1 - s2^2 = 0 -> s2 = 1
# 2*s2 + 1 - s3^2 = 0 -> s3 = sqrt(3)
# s1 - s2*s3 = 0 -> s1 = sqrt(3)
S_DI = np.array([[np.sqrt(3), 1.0], [1.0, np.sqrt(3)]])
K_DI = np.array([[1.0, np.sqrt(3)]])
# s^2 + sqrt(3)*s + 1 = 0 -> s = -sqrt(3)/2 -/+ 0.5j
E_DI = np.array([-np.sqrt(3) / 2 - 0.5j, -np.sqrt(3) / 2 + 0.5j])


def test_scalar_unstable_plant():
    K, S, E = lqr([[1.0]], [[1.0]], [[3.0]], [[1.0]])
    # 2*S - S^2 + 3 = 0 -> S = 3; K = S = 3; E = 1 - 3 = -2
    close(K, [[3.0]])
    close(S, [[3.0]])
    close(E, [-2.0])


def test_scalar_with_nonunit_b_and_r():
    K, S, E = lqr([[2.0]], [[3.0]], [[5.0]], [[4.0]])
    # root = sqrt(a^2 + b^2*q/r) = sqrt(4 + 9*5/4) = sqrt(15.25)
    root = np.sqrt(15.25)
    # S = r*(a + root)/b^2 = 4*(2 + root)/9
    close(S, [[4 * (2 + root) / 9]])
    # K = b*S/r = (2 + root)/3
    close(K, [[(2 + root) / 3]])
    # E = a - b*K = -root
    close(E, [-root])


def test_return_dimensions():
    A, B = double_integrator()
    K, S, E = lqr(A, B, np.eye(2), np.eye(1))
    assert np.asarray(K).shape == (1, 2)
    assert np.asarray(S).shape == (2, 2)
    assert np.asarray(E).shape == (2,)


def test_double_integrator():
    A, B = double_integrator()
    K, S, E = lqr(A, B, np.eye(2), np.eye(1))
    close(K, K_DI)
    close(S, S_DI)
    close(by_imag(E), E_DI)


def test_scalar_cross_weight():
    K, S, E = lqr([[1.0]], [[1.0]], [[5.0]], [[1.0]], [[1.0]])
    # 2*S - (S + 1)^2 + 5 = 0 -> S^2 = 4 -> S = 2
    close(S, [[2.0]])
    # K = (b*S + n)/r = 3; E = 1 - 3 = -2
    close(K, [[3.0]])
    close(E, [-2.0])


def test_matrix_cross_weight():
    A, B = double_integrator()
    # Built from S = [[3,1],[1,1]], K = [2,3], R = 1:
    # N = K' - S*B = [2,3]' - [1,1]' = [1,2]'
    # Q = K'K - (A'S + SA) = [[4,6],[6,9]] - [[0,3],[3,2]] = [[4,3],[3,7]]
    Q = np.array([[4.0, 3.0], [3.0, 7.0]])
    N = np.array([[1.0], [2.0]])
    K, S, E = lqr(A, B, Q, np.eye(1), N)
    close(K, [[2.0, 3.0]])
    close(S, [[3.0, 1.0], [1.0, 1.0]])
    # s^2 + 3*s + 2 = 0 -> s = -2, -1
    close(np.sort(np.real(E)), [-2.0, -1.0])
    close(np.imag(E), [0.0, 0.0], atol=1e-8)


def test_two_decoupled_inputs():
    A = np.diag([1.0, 0.0])
    B = np.eye(2)
    Q = np.diag([3.0, 4.0])
    R = np.eye(2)
    K, S, E = lqr(A, B, Q, R)
    # first: 1 + sqrt(1 + 3) = 3; second: 0 + sqrt(4) = 2
    close(K, np.diag([3.0, 2.0]), atol=1e-9)
    close(S, np.diag([3.0, 2.0]), atol=1e-9)
    # E = 1 - 3 = -2 and 0 - 2 = -2
    close(E, [-2.0, -2.0])


def test_state_space_object():
    A, B = double_integrator()
    sys = ss(A, B, np.eye(2), np.zeros((2, 1)))
    K, S, E = lqr(sys, np.eye(2), np.eye(1))
    close(K, K_DI)
    close(S, S_DI)
    close(by_imag(E), E_DI)


def test_state_space_object_with_cross_weight():
    sys = ss([[1.0]], [[1.0]], [[1.0]], [[0.0]])
    K, S, E = lqr(sys, [[5.0]], [[1.0]], [[1.0]])
    # 2*S - (S + 1)^2 + 5 = 0 -> S = 2; K = 3; E = -2
    close(K, [[3.0]])
    close(S, [[2.0]])
    close(E, [-2.0])


def test_discrete_system_uses_dlqr():
    sys = ss([[1.0]], [[1.0]], [[1.0]], [[0.0]], True)
    K, S, E = lqr(sys, [[1.0]], [[1.0]])
    # S = S - S^2/(1 + S) + 1 -> S^2 - S - 1 = 0 -> S = (1 + sqrt(5))/2
    phi = (1 + np.sqrt(5)) / 2
    close(S, [[phi]])
    # K = S/(1 + S) = 1/phi
    close(K, [[1 / phi]])
    # E = 1 - 1/phi
    close(E, [1 - 1 / phi])


def test_scipy_method():
    A, B = double_integrator()
    K, S, E = lqr(A, B, np.eye(2), np.eye(1), method='scipy')
    close(K, K_DI)
    close(S, S_DI)
    close(by_imag(E), E_DI)


def test_integral_action():
    # x' = u, z' = x; augmented Q = I, R = 1 is the double integrator
    # with state order [x, z] instead of [z, x]
    K, S, E = lqr([[0.0]], [[1.0]], np.eye(2), np.eye(1),
                  integral_action=np.array([[1.0]]))
    # K = [K_x, K_z] = [sqrt(3), 1]
    close(K, [[np.sqrt(3), 1.0]])
    # swapping the two states of S_DI gives the same matrix
    close(S, S_DI)
    close(by_imag(E), E_DI)


def test_very_small_result():
    K, S, E = lqr([[0.0]], [[1.0]], [[1e-24]], [[1.0]])
    # S = sqrt(q*r)/b = 1e-12; K = sqrt(q/r) = 1e-12; E = -b*K = -1e-12
    close(K, [[1e-12]])
    close(S, [[1e-12]])
    close(E, [-1e-12])


def test_very_large_result():
    K, S, E = lqr([[0.0]], [[1.0]], [[1e24]], [[1.0]])
    # S = sqrt(q*r)/b = 1e12; K = sqrt(q/r) = 1e12; E = -1e12
    close(K, [[1e12]])
    close(S, [[1e12]])
    close(E, [-1e12])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_cost_in_other_units(scale):
    A, B = double_integrator()
    K, S, E = lqr(A, B, scale * np.eye(2), scale * np.eye(1))
    # scaling J leaves K and E unchanged and multiplies S by scale
    close(K, K_DI)
    close(S, scale * S_DI)
    close(by_imag(E), E_DI)


def test_second_call_after_changing_q_in_place():
    A = np.array([[1.0]])
    B = np.array([[1.0]])
    Q = np.array([[3.0]])
    R = np.array([[1.0]])
    lqr(A, B, Q, R)
    Q[0, 0] = 8.0
    K, S, E = lqr(A, B, Q, R)
    # S = 1 + sqrt(1 + 8) = 4; K = 4; E = 1 - 4 = -3
    close(K, [[4.0]])
    close(S, [[4.0]])
    close(E, [-3.0])


def test_second_call_on_same_system_with_new_r():
    sys = ss([[0.0]], [[1.0]], [[1.0]], [[0.0]])
    lqr(sys, [[4.0]], [[1.0]])
    K, S, E = lqr(sys, [[4.0]], [[4.0]])
    # S = sqrt(q*r) = 4; K = sqrt(q/r) = 1; E = -1
    close(K, [[1.0]])
    close(S, [[4.0]])
    close(E, [-1.0])
