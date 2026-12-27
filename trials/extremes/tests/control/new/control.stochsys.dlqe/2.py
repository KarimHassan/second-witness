import numpy as np
import pytest

from control.stochsys import dlqe

# Scalar case, from x_e[n+1] = a x_e[n] + L (y[n] - c x_e[n]).
# The error covariance of this predictor obeys, at the optimum,
#   P = a^2 P - (a P c)^2 / (c^2 P + r) + g^2 q
#   L = a P c / (c^2 P + r)
#   E = a - L c


def scalar(a, g, c, q, r, **kwargs):
    return dlqe([[a]], [[g]], [[c]], [[q]], [[r]], **kwargs)


def check_scalar(result, L_exp, P_exp, E_exp):
    L, P, E = result
    np.testing.assert_allclose(L, [[L_exp]], rtol=1e-6)
    np.testing.assert_allclose(P, [[P_exp]], rtol=1e-6)
    np.testing.assert_allclose(E, [E_exp], rtol=1e-6)


def test_return_shapes():
    A = np.array([[0.5, 0.1], [0.0, 0.8]])
    G = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    L, P, E = dlqe(A, G, C, [[1.0]], [[1.0]])
    assert np.shape(L) == (2, 1)
    assert np.shape(P) == (2, 2)
    assert np.shape(E) == (2,)


def test_scalar_golden_ratio():
    phi = (1 + np.sqrt(5)) / 2
    # a=g=c=q=r=1: P = P - P^2/(P+1) + 1 -> P^2 - P - 1 = 0 -> P = phi
    # L = phi/(phi+1) = 1/phi
    # E = 1 - 1/phi
    check_scalar(scalar(1, 1, 1, 1, 1), 1 / phi, phi, 1 - 1 / phi)


def test_scalar_with_noise_input_gain():
    # g^2 q = 4 * 0.21875 = 0.875
    # P=1: 0.25 - 0.25/2 + 0.875 = 1
    # L = 0.5*1/2 = 0.25 ; E = 0.5 - 0.25 = 0.25
    check_scalar(scalar(0.5, 2.0, 1.0, 0.21875, 1.0), 0.25, 1.0, 0.25)


def test_scalar_unstable_plant():
    # P=4: 4*4 - (2*4)^2/5 + 0.8 = 16 - 12.8 + 0.8 = 4
    # L = 2*4/5 = 1.6 ; E = 2 - 1.6 = 0.4
    check_scalar(scalar(2.0, 1.0, 1.0, 0.8, 1.0), 1.6, 4.0, 0.4)


def test_scipy_method():
    # same arithmetic as the unstable plant: L=1.6, P=4, E=0.4
    check_scalar(scalar(2.0, 1.0, 1.0, 0.8, 1.0, method='scipy'),
                 1.6, 4.0, 0.4)


def test_decoupled_two_states():
    A = np.diag([0.5, 2.0])
    I = np.eye(2)
    L, P, E = dlqe(A, I, I, np.diag([0.875, 0.8]), I)
    # channel 1: P=1, L=0.5*1/2=0.25, E=0.25
    # channel 2: P=4, L=2*4/5=1.6, E=0.4
    np.testing.assert_allclose(L, np.diag([0.25, 1.6]), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(P, np.diag([1.0, 4.0]), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(np.sort_complex(E), [0.25, 0.4], rtol=1e-6)


def test_coupled_nonsymmetric_dynamics():
    A = np.array([[1.0, 1.0], [0.0, 0.0]])
    G = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    L, P, E = dlqe(A, G, C, [[1.0]], [[1.0]])
    phi = (1 + np.sqrt(5)) / 2
    # Second state is pure noise: p22 = q = 1, p12 = 0
    # p11 = p11 + 1 - p11^2/(p11+1) -> p11^2 - p11 - 1 = 0 -> p11 = phi
    # L = [phi/(phi+1), 0] = [1/phi, 0]
    # A - LC = [[1-1/phi, 1], [0, 0]] -> eigenvalues 0 and 1-1/phi
    np.testing.assert_allclose(L, [[1 / phi], [0.0]], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(P, [[phi, 0.0], [0.0, 1.0]],
                               rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(np.sort_complex(E), [0.0, 1 - 1 / phi],
                               rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_noise_covariances_in_other_units(s):
    # Scaling q and r by s scales P by s and leaves L and E unchanged:
    # P = 1*s, L = 0.25, E = 0.25
    check_scalar(scalar(0.5, 1.0, 1.0, 0.875 * s, 1.0 * s),
                 0.25, 1.0 * s, 0.25)


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_output_in_other_units(k):
    # y -> k y: c = k, r = k^2. P = 1, E = 0.25 unchanged
    # L = 0.5*1*k/(k^2 + k^2) = 0.25/k
    check_scalar(scalar(0.5, 1.0, k, 0.875, k**2), 0.25 / k, 1.0, 0.25)


def test_second_call_after_changing_qn_in_place():
    A = np.array([[0.5]])
    G = np.array([[1.0]])
    C = np.array([[1.0]])
    QN = np.array([[0.875]])
    RN = np.array([[1.0]])
    # P=1: 0.25 - 0.125 + 0.875 = 1 ; L = 0.25 ; E = 0.25
    check_scalar(dlqe(A, G, C, QN, RN), 0.25, 1.0, 0.25)
    QN[0, 0] = 11 / 6
    # P=2: 0.25*2 - (0.5*2)^2/3 + 11/6 = 1/2 - 1/3 + 11/6 = 2
    # L = 0.5*2/3 = 1/3 ; E = 0.5 - 1/3 = 1/6
    check_scalar(dlqe(A, G, C, QN, RN), 1 / 3, 2.0, 1 / 6)


# LOOKS WRONG: P is said to solve A P + P A^T - (P C^T + G N) R^{-1} (C P + N^T G^T) + G Q G^T = 0, but I would expect P = A P A^T - A P C^T (C P C^T + R)^{-1} C P A^T + G Q G^T (for N = 0), because the stated equation is the continuous-time one and the function is discrete-time; these tests use the discrete one.
# LOOKS WRONG: NN is described as "not yet supported", but the signature (as N) and the example dlqe(A, G, C, QN, RN, NN) offer it; I would expect the example to be removed or the support to be documented.
