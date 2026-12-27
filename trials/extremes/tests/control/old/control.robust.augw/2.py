import numpy as np
import pytest
import control
from control.robust import augw

# Convention, from the documented use (hinfsyn/h2syn, weights on S, KS, T):
# inputs are [r; u], outputs are [z1; z2; z3; e], with u = K e and e = r - G u.
# So S = (I+GK)^-1, T = GK(I+GK)^-1, and
#   P = [[W1, -W1 G],
#        [0,   W2  ],
#        [0,   W3 G],
#        [I,  -G   ]]
# Blocks belonging to a weighting that is None are omitted.

FREQS = [0.1j, 1j, 7j]


def resp(sys, s):
    """Frequency response C (sI - A)^-1 B + D as a 2-D array."""
    s_eye = s * np.eye(sys.A.shape[0])
    return sys.C @ np.linalg.solve(s_eye - sys.A, sys.B.astype(complex)) + sys.D


def siso_g():
    return control.ss([[-1.0]], [[1.0]], [[1.0]], [[0.0]])  # G = 1/(s+1)


def siso_w1():
    return control.ss([[-2.0]], [[1.0]], [[3.0]], [[0.0]])  # W1 = 3/(s+2)


def siso_w2():
    return control.ss([[-4.0]], [[1.0]], [[2.0]], [[0.5]])  # W2 = 0.5 + 2/(s+4)


def siso_w3():
    return control.ss([[-5.0]], [[1.0]], [[10.0]], [[1.0]])  # W3 = 1 + 10/(s+5)


def mimo_g():
    # ny = 2, nu = 3
    return control.ss(
        [[-1.0, 0.2], [0.0, -3.0]],
        [[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]],
        [[1.0, 1.0], [0.0, 2.0]],
        [[0.1, 0.0, 0.0], [0.0, 0.0, 0.3]],
    )


def test_returns_statespace():
    p = augw(siso_g(), siso_w1(), siso_w2(), siso_w3())
    assert isinstance(p, control.StateSpace)


def test_siso_all_weights_hand_values_at_s_equals_j():
    p = augw(siso_g(), 2, 3, 4)
    g = 0.5 - 0.5j  # 1/(1+j) = (1-j)/2
    expected = np.array([
        [2, -1 + 1j],  # [W1, -W1 G] = [2, -2*(0.5-0.5j)]
        [0, 3],        # [0, W2]
        [0, 2 - 2j],   # [0, W3 G] = 4*(0.5-0.5j)
        [1, -g],       # [I, -G] = [1, -0.5+0.5j]
    ])
    np.testing.assert_allclose(resp(p, 1j), expected, atol=1e-10)


@pytest.mark.parametrize("s", FREQS)
def test_siso_dynamic_weights(s):
    p = augw(siso_g(), siso_w1(), siso_w2(), siso_w3())
    g = 1 / (s + 1)
    w1 = 3 / (s + 2)
    w2 = 0.5 + 2 / (s + 4)
    w3 = 1 + 10 / (s + 5)
    expected = np.array([
        [w1, -w1 * g],  # z1 = W1 (r - G u)
        [0, w2],        # z2 = W2 u
        [0, w3 * g],    # z3 = W3 G u
        [1, -g],        # e = r - G u
    ])
    np.testing.assert_allclose(resp(p, s), expected, atol=1e-10)


def test_only_w1():
    p = augw(siso_g(), w1=2)
    g = 0.5 - 0.5j  # 1/(1+j)
    expected = np.array([
        [2, -2 * g],  # [W1, -W1 G]
        [1, -g],      # [I, -G]
    ])
    np.testing.assert_allclose(resp(p, 1j), expected, atol=1e-10)


def test_only_w2():
    p = augw(siso_g(), w2=3)
    g = 0.5 - 0.5j  # 1/(1+j)
    expected = np.array([
        [0, 3],   # [0, W2]
        [1, -g],  # [I, -G]
    ])
    np.testing.assert_allclose(resp(p, 1j), expected, atol=1e-10)


def test_only_w3():
    p = augw(siso_g(), w3=4)
    g = 0.5 - 0.5j  # 1/(1+j)
    expected = np.array([
        [0, 4 * g],  # [0, W3 G]
        [1, -g],     # [I, -G]
    ])
    np.testing.assert_allclose(resp(p, 1j), expected, atol=1e-10)


@pytest.mark.parametrize("s", FREQS)
def test_mimo_scalar_weights_become_scaled_identity(s):
    g = mimo_g()
    p = augw(g, 2.0, 3.0, 4.0)
    G = resp(g, s)
    I2, I3 = np.eye(2), np.eye(3)
    Z22, Z32 = np.zeros((2, 2)), np.zeros((3, 2))
    expected = np.block([
        [2 * I2, -2 * G],  # W1 = 2 I_ny
        [Z32, 3 * I3],     # W2 = 3 I_nu
        [Z22, 4 * G],      # W3 = 4 I_ny
        [I2, -G],
    ])
    assert p.noutputs == 9  # ny + nu + ny + ny = 2+3+2+2
    assert p.ninputs == 5   # ny + nu = 2+3
    np.testing.assert_allclose(resp(p, s), expected, atol=1e-10)


def test_mimo_rectangular_weights():
    g = mimo_g()
    D1 = np.array([[1.0, 2.0]])                               # k1=1, ny=2
    D2 = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])        # k2=2, nu=3
    D3 = np.array([[1.0, 0.0], [0.0, 3.0], [1.0, 1.0]])       # k3=3, ny=2
    w1 = control.ss([], [], [], D1)
    w2 = control.ss([], [], [], D2)
    w3 = control.ss([], [], [], D3)
    p = augw(g, w1, w2, w3)
    s = 1j
    G = resp(g, s)
    expected = np.block([
        [D1, -D1 @ G],
        [np.zeros((2, 2)), D2],
        [np.zeros((3, 2)), D3 @ G],
        [np.eye(2), -G],
    ])
    assert p.noutputs == 8  # k1 + k2 + k3 + ny = 1+2+3+2
    assert p.ninputs == 5   # ny + nu = 2+3
    np.testing.assert_allclose(resp(p, s), expected, atol=1e-10)


def test_closed_loop_gives_weighted_S_KS_T():
    g = mimo_g()
    p = augw(g, 2.0, 3.0, 4.0)
    K = np.array([[0.5, 0.1], [0.0, 0.4], [0.2, -0.3]])  # static, nu x ny
    s = 2j
    P = resp(p, s)
    G = resp(g, s)
    nz, nw = 7, 2  # nz = ny+nu+ny = 2+3+2, nw = ny
    P11, P12 = P[:nz, :nw], P[:nz, nw:]
    P21, P22 = P[nz:, :nw], P[nz:, nw:]
    closed = P11 + P12 @ K @ np.linalg.solve(np.eye(2) - P22 @ K, P21)
    S = np.linalg.inv(np.eye(2) + G @ K)  # sensitivity
    T = G @ K @ S                         # complementary sensitivity
    expected = np.vstack([2 * S, 3 * K @ S, 4 * T])
    np.testing.assert_allclose(closed, expected, atol=1e-10)


def test_all_none_raises_value_error():
    with pytest.raises(ValueError):
        augw(siso_g())


# NOT SETTLED: a 1-by-1 LTI weighting with a plant where ny or nu exceeds 1. Should it count as "scalar" and be replicated as I*w, or be rejected for not having ny (or nu) columns?
