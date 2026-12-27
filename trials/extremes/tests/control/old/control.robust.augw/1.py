import numpy as np
import pytest
from control import StateSpace, ss, tf
from control.robust import augw


def evaluate(p, s):
    return np.asarray(p(s, squeeze=False), dtype=complex)


def check(p, s, expected):
    expected = np.asarray(expected, dtype=complex)
    actual = evaluate(p, s)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def static(d):
    return ss([], [], [], d)


def siso_g():
    return ss(-1, 1, 1, 0)  # G(s) = 1/(s+1)


def siso_w1():
    return ss(-2, 1, 1, 0)  # W1(s) = 1/(s+2)


def siso_w3():
    return ss(-3, 1, 2, 1)  # W3(s) = 2/(s+3) + 1


def test_all_weights_none_raises_value_error():
    with pytest.raises(ValueError):
        augw(siso_g())


def test_returns_state_space():
    assert isinstance(augw(siso_g(), 1, 2, 3), StateSpace)


def test_siso_all_weights_at_s_equals_1():
    p = augw(siso_g(), siso_w1(), 3, siso_w3())
    # G = 1/2, W1 = 1/3, W2 = 3, W3 = 2/4 + 1 = 3/2
    expected = [
        [1 / 3, -1 / 6],  # [W1, -W1*G] = [1/3, -(1/3)(1/2)]
        [0, 3],           # [0, W2]
        [0, 3 / 4],       # [0, W3*G] = (3/2)(1/2)
        [1, -1 / 2],      # [I, -G]
    ]
    check(p, 1.0, expected)


def test_siso_all_weights_at_imaginary_frequency():
    p = augw(siso_g(), siso_w1(), 3, siso_w3())
    s = 2j
    g = 1 / (s + 1)       # plant
    w1 = 1 / (s + 2)      # weight on S
    w3 = 2 / (s + 3) + 1  # weight on T
    expected = [
        [w1, -w1 * g],
        [0, 3],
        [0, w3 * g],
        [1, -g],
    ]
    check(p, s, expected)


def test_siso_closed_loop_gives_weighted_s_ks_t():
    p = augw(siso_g(), siso_w1(), 3, siso_w3())
    m = evaluate(p, 1.0)
    assert m.shape == (4, 2)
    k = 4.0
    # z = (P11 + P12 K (1 - P22 K)^-1 P21) w
    closed = m[:3, :1] + m[:3, 1:] * k / (1 - m[3, 1] * k) @ m[3:, :1]
    # G = 1/2, S = 1/(1 + 4/2) = 1/3, KS = 4/3, T = 2/3
    # W1*S = (1/3)(1/3) = 1/9
    # W2*KS = 3*4/3 = 4
    # W3*T = (3/2)(2/3) = 1
    np.testing.assert_allclose(closed, [[1 / 9], [4], [1]], rtol=1e-9)


def test_only_w1():
    p = augw(siso_g(), w1=5)
    # G(1) = 1/2
    check(p, 1.0, [[5, -2.5],   # [5, -5*1/2]
                   [1, -0.5]])  # [I, -G]


def test_only_w2():
    p = augw(siso_g(), w2=5)
    check(p, 1.0, [[0, 5],      # [0, W2]
                   [1, -0.5]])  # [I, -G]


def test_only_w3():
    p = augw(siso_g(), w3=5)
    check(p, 1.0, [[0, 2.5],    # [0, 5*1/2]
                   [1, -0.5]])  # [I, -G]


def test_w1_and_w3_without_w2():
    p = augw(siso_g(), w1=2, w3=6)
    check(p, 1.0, [[2, -1],     # [2, -2*1/2]
                   [0, 3],      # [0, 6*1/2]
                   [1, -0.5]])


def test_transfer_function_plant_and_weights():
    p = augw(tf([1], [1, 1]), w1=tf([1], [1, 2]), w2=tf([2], [1, 1]))
    assert isinstance(p, StateSpace)
    # G(1) = 1/2, W1(1) = 1/3, W2(1) = 2/2 = 1
    check(p, 1.0, [[1 / 3, -1 / 6],
                   [0, 1],
                   [1, -1 / 2]])


def test_mimo_scalar_weights_become_identity_times_w():
    c = np.array([[1.0, 2.0], [3.0, 4.0]])
    g = ss(-np.eye(2), np.eye(2), c, np.zeros((2, 2)))  # G = c/(s+1)
    p = augw(g, 2, 3, 4)
    # G(1) = c/2 = [[0.5, 1], [1.5, 2]]
    expected = [
        [2, 0, -1, -2],     # [2I, -2G]
        [0, 2, -3, -4],
        [0, 0, 3, 0],       # [0, 3I]
        [0, 0, 0, 3],
        [0, 0, 2, 4],       # [0, 4G]
        [0, 0, 6, 8],
        [1, 0, -0.5, -1],   # [I, -G]
        [0, 1, -1.5, -2],
    ]
    check(p, 1.0, expected)


def test_nonsquare_scalar_weights_use_ny_and_nu():
    g = static([[1, 2, 3], [4, 5, 6]])  # ny = 2, nu = 3
    p = augw(g, 2, 3, 4)
    expected = [
        [2, 0, -2, -4, -6],     # [2*I2, -2G]
        [0, 2, -8, -10, -12],
        [0, 0, 3, 0, 0],        # [0, 3*I3]
        [0, 0, 0, 3, 0],
        [0, 0, 0, 0, 3],
        [0, 0, 4, 8, 12],       # [0, 4G]
        [0, 0, 16, 20, 24],
        [1, 0, -1, -2, -3],     # [I2, -G]
        [0, 1, -4, -5, -6],
    ]
    check(p, 1.0, expected)


def test_nonsquare_matrix_weights():
    g = static([[1, 2, 3], [4, 5, 6]])         # ny = 2, nu = 3
    w1 = static([[1, 2]])                      # 1-by-ny
    w2 = static([[1, 0, 1], [0, 2, 0]])        # 2-by-nu
    w3 = static([[1, 0], [0, 1], [1, -1]])     # 3-by-ny
    p = augw(g, w1, w2, w3)
    expected = [
        [1, 2, -9, -12, -15],   # W1*G = [1+8, 2+10, 3+12]
        [0, 0, 1, 0, 1],        # [0, W2]
        [0, 0, 0, 2, 0],
        [0, 0, 1, 2, 3],        # W3*G row 1 = G row 1
        [0, 0, 4, 5, 6],        # row 2 = G row 2
        [0, 0, -3, -3, -3],     # row 3 = G row 1 - G row 2
        [1, 0, -1, -2, -3],     # [I, -G]
        [0, 1, -4, -5, -6],
    ]
    check(p, 1.0, expected)


# NOT SETTLED: whether a 1-by-1 LTI weighting counts as "scalar" when ny or nu exceeds 1. Should it be replicated as I*w, or rejected for not having ny (or nu) columns?
