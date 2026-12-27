import numpy as np
import pytest

from control.stochsys import dlqe

RTOL = 1e-6


def check(result, L_exp, P_exp, E_exp, rtol=RTOL):
    L, P, E = result
    np.testing.assert_allclose(L, L_exp, rtol=rtol, atol=0)
    np.testing.assert_allclose(P, P_exp, rtol=rtol, atol=0)
    np.testing.assert_allclose(
        np.sort_complex(E), np.sort_complex(E_exp), rtol=rtol, atol=0)


# Scalar discrete Riccati equation for the predictor form in the docstring:
#   P = a^2 P - (a P c)^2 / (c^2 P + r) + g^2 q
#   L = a P c / (c^2 P + r),   E = a - L c


def test_scalar_integrator():
    # a=c=g=1, q=1, r=2: P = P - P^2/(P+2) + 1 -> P^2 - P - 2 = 0 -> P = 2
    # L = 2/(2+2) = 0.5;  E = 1 - 0.5 = 0.5
    result = dlqe([[1]], [[1]], [[1]], [[1]], [[2]])
    check(result, [[0.5]], [[2.0]], [0.5])


def test_scalar_unstable_plant():
    # a=2, c=g=1, r=1, q=0.8: P=4 gives 4*4*1/(4+1) + 0.8 = 3.2 + 0.8 = 4
    # L = 2*4/(4+1) = 1.6;  E = 2 - 1.6 = 0.4
    result = dlqe([[2]], [[1]], [[1]], [[0.8]], [[1]])
    check(result, [[1.6]], [[4.0]], [0.4])


def test_scalar_non_unit_g_and_c():
    # a=0.5, g=3, c=2, r=1, q=35/162, P=2:
    #   a^2 P r/(c^2 P + r) + g^2 q = 0.5/9 + 35/18 = 1/18 + 35/18 = 2
    # L = 0.5*2*2/9 = 2/9;  E = 0.5 - 2*2/9 = 1/18
    result = dlqe([[0.5]], [[3]], [[2]], [[35 / 162]], [[1]])
    check(result, [[2 / 9]], [[2.0]], [1 / 18])


def test_coupled_two_state_single_output():
    # A=[[.5,.25],[0,.5]], C=[1,0], R=4, choose P=4I:
    #   A P A' = [[1.25,.5],[.5,1]];  A P C' = [2,0]';  C P C' + R = 8
    #   Q = P - A P A' + [[.5,0],[0,0]] = [[3.25,-.5],[-.5,3]]
    # L = [2,0]'/8 = [.25,0]';  A - L C = [[.25,.25],[0,.5]] -> E = .25, .5
    L, P, E = dlqe([[0.5, 0.25], [0, 0.5]], np.eye(2), [[1, 0]],
                   [[3.25, -0.5], [-0.5, 3]], [[4]])
    np.testing.assert_allclose(L, [[0.25], [0]], rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(P, 4 * np.eye(2), rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(np.sort_complex(E), [0.25, 0.5], rtol=RTOL)


def test_two_decoupled_channels():
    # channel 1 is the integrator case: P=2, L=.5, E=.5
    # channel 2 is the unstable case:   P=4, L=1.6, E=.4
    L, P, E = dlqe(np.diag([1.0, 2.0]), np.eye(2), np.eye(2),
                   np.diag([1.0, 0.8]), np.diag([2.0, 1.0]))
    np.testing.assert_allclose(L, np.diag([0.5, 1.6]), rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(P, np.diag([2.0, 4.0]), rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(np.sort_complex(E), [0.4, 0.5], rtol=RTOL)


def test_rectangular_g_with_zero_dynamics():
    # A=0: P = G Q G' = [1,2]' 3 [1,2] = [[3,6],[6,12]];  L = 0
    L, P, E = dlqe(np.zeros((2, 2)), [[1], [2]], [[1, 0]], [[3]], [[1]])
    np.testing.assert_allclose(P, [[3, 6], [6, 12]], rtol=RTOL)
    np.testing.assert_allclose(L, np.zeros((2, 1)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(E, [0, 0], rtol=0, atol=1e-7)


def test_output_shapes():
    # n=2 states, p=1 output: L is n x p, P is n x n, E has n entries
    L, P, E = dlqe([[0.5, 0.25], [0, 0.5]], [[0], [1]], [[1, 0]],
                   [[1]], [[1]])
    assert np.shape(L) == (2, 1)
    assert np.shape(P) == (2, 2)
    assert np.shape(E) == (2,)


def test_scipy_method():
    # same as the integrator case: L=.5, P=2, E=.5
    result = dlqe([[1]], [[1]], [[1]], [[1]], [[2]], method='scipy')
    check(result, [[0.5]], [[2.0]], [0.5])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_noise_covariances_in_other_units(s):
    # Scaling Q and R by s scales P by s; L and E do not change
    # P = 2*s;  L = 0.5;  E = 0.5
    result = dlqe([[1]], [[1]], [[1]], [[1 * s]], [[2 * s]])
    check(result, [[0.5]], [[2 * s]], [0.5])


def test_very_small_gain_from_large_output_units():
    # y in units giving c=1e12, r=2e24
    # P = 2;  L = 2*1e12/(2e24 + 2e24) = 5e-13;  E = 1 - 5e-13*1e12 = 0.5
    result = dlqe([[1]], [[1]], [[1e12]], [[1]], [[2e24]])
    check(result, [[5e-13]], [[2.0]], [0.5])


def test_very_large_gain_from_small_output_units():
    # c=1e-12, r=2e-24
    # P = 2;  L = 2*1e-12/(2e-24 + 2e-24) = 5e11;  E = 0.5
    result = dlqe([[1]], [[1]], [[1e-12]], [[1]], [[2e-24]])
    check(result, [[5e11]], [[2.0]], [0.5])


def test_second_call_after_changing_rn_in_place():
    A = np.array([[1.0]])
    G = np.array([[1.0]])
    C = np.array([[1.0]])
    Q = np.array([[1.0]])
    R = np.array([[2.0]])
    # r=2: P=2, L=.5, E=.5
    check(dlqe(A, G, C, Q, R), [[0.5]], [[2.0]], [0.5])
    R[0, 0] = 6.0
    # r=6: P^2 - P - 6 = 0 -> P=3;  L = 3/9 = 1/3;  E = 2/3
    check(dlqe(A, G, C, Q, R), [[1 / 3]], [[3.0]], [2 / 3])


def test_second_call_after_changing_a_in_place():
    A = np.array([[1.0]])
    G = np.array([[1.0]])
    C = np.array([[1.0]])
    Q = np.array([[0.8]])
    R = np.array([[1.0]])
    dlqe(A, G, C, Q, R)
    A[0, 0] = 2.0
    # a=2, q=.8, r=1: P=4, L=1.6, E=0.4
    check(dlqe(A, G, C, Q, R), [[1.6]], [[4.0]], [0.4])

# LOOKS WRONG: P solves "A P + P A^T - (P C^T + G N) R^-1 (C P + N^T G^T) + G Q G^T = 0", expected P = A P A^T - A P C^T (C P C^T + R)^-1 C P A^T + G Q G^T, because the stated one is the continuous-time equation.
# LOOKS WRONG: NN is "not yet supported", yet an example calls dlqe(A, G, C, QN, RN, NN) and the noise model defines E{w v^T} = NN, expected the example to be removed or NN to be supported, because the statements contradict each other.
# LOOKS WRONG: the signature line reads "dlqe(A, G, C, QN, RN, [, N])", expected "dlqe(A, G, C, QN, RN[, NN])", because of the extra comma and the different name for the cross covariance.
