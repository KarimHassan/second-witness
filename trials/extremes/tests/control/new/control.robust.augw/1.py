import numpy as np
import pytest

import control as ct
from control.robust import augw

# Layout used throughout (hinfsyn convention: inputs [w; u], measurement last,
# u = K y, so that w -> z1, z2, z3 are W1 S, W2 K S, W3 T):
#   z1 = W1 (w - G u)
#   z2 = W2 u
#   z3 = W3 G u
#   y  = w - G u


def check(p, s, expected):
    """Compare p(s) with expected: relative for nonzeros, near-exact zeros."""
    expected = np.array(expected, dtype=complex)
    got = np.asarray(p(s))
    assert got.shape == expected.shape
    nz = expected != 0
    np.testing.assert_allclose(got[nz], expected[nz], rtol=1e-6, atol=0)
    zero_limit = 1e-9 * np.min(np.abs(expected[nz]))
    assert np.all(np.abs(got[~nz]) <= zero_limit)


def first_order(gain, pole=1.0):
    """State-space form of gain / (s + pole)."""
    return ct.ss([[-pole]], [[1.0]], [[gain]], [[0.0]])


def test_all_scalar_weights_siso():
    g = first_order(2.0)  # G(1) = 2/(1+1) = 1
    p = augw(g, w1=3, w2=4, w3=5)
    assert isinstance(p, ct.StateSpace)
    check(p, 1.0, [
        [3, -3],  # W1, -W1*G = -3*1
        [0, 4],   # 0, W2
        [0, 5],   # 0, W3*G = 5*1
        [1, -1],  # I, -G
    ])


def test_dynamic_plant_and_weights_at_complex_frequency():
    g = first_order(2.0)  # G(j) = 2/(1+j) = 1-1j
    w1 = first_order(2.0)  # W1(j) = 2/(1+j) = 1-1j
    w2 = first_order(4.0)  # W2(j) = 4/(1+j) = 2-2j
    w3 = first_order(6.0)  # W3(j) = 6/(1+j) = 3-3j
    p = augw(g, w1, w2, w3)
    check(p, 1j, [
        [1 - 1j, 2j],   # -W1*G = -(1-1j)^2 = 2j
        [0, 2 - 2j],    # W2
        [0, -6j],       # W3*G = (3-3j)(1-1j) = -6j
        [1, -1 + 1j],   # -G
    ])


def test_only_w1():
    p = augw(first_order(2.0), w1=3)  # G(1) = 1
    check(p, 1.0, [
        [3, -3],  # W1, -W1*G
        [1, -1],  # I, -G
    ])


def test_only_w2():
    p = augw(first_order(2.0), w2=4)  # G(1) = 1
    check(p, 1.0, [
        [0, 4],   # 0, W2
        [1, -1],  # I, -G
    ])


def test_only_w3():
    p = augw(first_order(2.0), w3=5)  # G(1) = 1
    check(p, 1.0, [
        [0, 5],   # 0, W3*G = 5*1
        [1, -1],  # I, -G
    ])


def mimo_plant():
    # G(s) = B/(s+1), 2 outputs, 3 inputs
    return ct.ss(-np.eye(2), [[1, 0, 2], [0, 1, 3]], np.eye(2),
                 np.zeros((2, 3)))


def test_mimo_scalar_weights_expand_to_identity():
    # G(1) = B/2 = [[0.5, 0, 1], [0, 0.5, 1.5]]
    p = augw(mimo_plant(), w1=2, w2=3, w3=4)
    check(p, 1.0, [
        # w (2 columns), u (3 columns)
        [2, 0, -1, 0, -2],    # -2*[0.5, 0, 1]
        [0, 2, 0, -1, -3],    # -2*[0, 0.5, 1.5]
        [0, 0, 3, 0, 0],      # W2 = 3*I3
        [0, 0, 0, 3, 0],
        [0, 0, 0, 0, 3],
        [0, 0, 2, 0, 4],      # 4*[0.5, 0, 1]
        [0, 0, 0, 2, 6],      # 4*[0, 0.5, 1.5]
        [1, 0, -0.5, 0, -1],  # I2, -G
        [0, 1, 0, -0.5, -1.5],
    ])


def test_mimo_nonsquare_weights():
    # G(1) = [[0.5, 0, 1], [0, 0.5, 1.5]]
    w1 = ct.ss([[1.0, 2.0]])                             # 1-by-2
    w2 = ct.ss([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]])       # 2-by-3
    w3 = ct.ss([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])     # 3-by-2
    p = augw(mimo_plant(), w1, w2, w3)
    check(p, 1.0, [
        [1, 2, -0.5, -1, -4],   # -W1*G = -[0.5, 0+2*0.5, 1+2*1.5]
        [0, 0, 1, 0, 1],        # W2 row 1
        [0, 0, 0, 2, 0],        # W2 row 2
        [0, 0, 0.5, 0, 1],      # G row 1
        [0, 0, 0, 0.5, 1.5],    # G row 2
        [0, 0, 0.5, 0.5, 2.5],  # G row 1 + G row 2
        [1, 0, -0.5, 0, -1],
        [0, 1, 0, -0.5, -1.5],
    ])


def test_very_small_plant_gain():
    g = first_order(2e-12)  # G(1) = 2e-12/2 = 1e-12
    p = augw(g, w1=3, w2=4, w3=5)
    check(p, 1.0, [
        [3, -3e-12],  # -3*1e-12
        [0, 4],
        [0, 5e-12],   # 5*1e-12
        [1, -1e-12],
    ])


def test_very_large_plant_gain():
    g = first_order(2e12)  # G(1) = 2e12/2 = 1e12
    p = augw(g, w1=3, w2=4, w3=5)
    check(p, 1.0, [
        [3, -3e12],  # -3*1e12
        [0, 4],
        [0, 5e12],   # 5*1e12
        [1, -1e12],
    ])


def test_very_small_weights():
    g = first_order(2.0)  # G(1) = 1
    p = augw(g, w1=1e-12, w2=2e-12, w3=3e-12)
    check(p, 1.0, [
        [1e-12, -1e-12],  # W1, -W1*1
        [0, 2e-12],
        [0, 3e-12],       # W3*1
        [1, -1],
    ])


def test_very_large_dynamic_weights():
    g = first_order(2.0)  # G(1) = 1
    p = augw(g, first_order(2e12), first_order(4e12), first_order(6e12))
    check(p, 1.0, [
        [1e12, -1e12],  # W1 = 2e12/2
        [0, 2e12],      # W2 = 4e12/2
        [0, 3e12],      # W3 = 6e12/2, times G = 1
        [1, -1],
    ])


def test_second_call_with_changed_weight():
    g = first_order(2.0)  # G(1) = 1
    first = augw(g, w1=3, w2=4)
    second = augw(g, w1=7, w2=4)
    check(second, 1.0, [
        [7, -7],  # W1 = 7, -7*1
        [0, 4],
        [1, -1],
    ])
    # the earlier result is unaffected
    check(first, 1.0, [
        [3, -3],
        [0, 4],
        [1, -1],
    ])


def test_second_call_with_changed_plant():
    w3 = first_order(10.0)  # W3(1) = 5
    augw(first_order(2.0), w3=w3)
    p = augw(first_order(8.0), w3=w3)  # G(1) = 4
    check(p, 1.0, [
        [0, 20],  # W3*G = 5*4
        [1, -4],
    ])


def test_all_weights_none_raises():
    with pytest.raises(ValueError):
        augw(first_order(2.0))


# NOT SETTLED: the docstring does not give the block layout or feedback sign of p; these tests assume inputs [w; u], outputs [z1; z2; z3; y] and y = w - G u. Is that the intended layout?
