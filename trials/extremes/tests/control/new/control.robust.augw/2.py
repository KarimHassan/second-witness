import numpy as np
import pytest
import control as ct
from control.robust import augw

# Expected layout, from "mixed sensitivity" (S, KS, T) and "suitable for hinfsyn":
# inputs [w; u], outputs [z1; z2; z3; v], with u = K v and
#   z1 = W1 (w - G u),  z2 = W2 u,  z3 = W3 G u,  v = w - G u
# so that closing the loop gives [W1 S; W2 KS; W3 T] with S = (I + G K)^-1.


def first_order(gain=1.0, pole=1.0):
    """G(s) = gain / (s + pole)."""
    return ct.ss([[-pole]], [[1.0]], [[gain]], [[0.0]])


def check(p, s, expected):
    """Relative comparison of nonzeros; zeros must be negligible."""
    got = np.asarray(p(s, squeeze=False))
    expected = np.asarray(expected, dtype=complex)
    assert got.shape == expected.shape
    nz = expected != 0
    np.testing.assert_allclose(got[nz], expected[nz], rtol=1e-6, atol=0)
    assert np.all(np.abs(got[~nz]) <= 1e-9 * np.abs(expected[nz]).min())


def test_all_scalar_weights_siso():
    p = augw(first_order(), w1=2, w2=3, w3=4)
    assert isinstance(p, ct.StateSpace)
    # G(j) = 1/(1+j) = 0.5 - 0.5j
    expected = [
        [2, -1 + 1j],    # W1 = 2, -W1 G = -2(0.5-0.5j)
        [0, 3],          # 0, W2 = 3
        [0, 2 - 2j],     # 0, W3 G = 4(0.5-0.5j)
        [1, -0.5 + 0.5j],  # I, -G
    ]
    check(p, 1j, expected)


def test_only_w1():
    p = augw(first_order(), w1=2)
    # [[W1, -W1 G], [I, -G]] with G(j) = 0.5-0.5j
    check(p, 1j, [[2, -1 + 1j], [1, -0.5 + 0.5j]])


def test_only_w2():
    p = augw(first_order(), w2=3)
    # [[0, W2], [I, -G]]
    check(p, 1j, [[0, 3], [1, -0.5 + 0.5j]])


def test_only_w3():
    p = augw(first_order(), w3=4)
    # [[0, W3 G], [I, -G]]; 4(0.5-0.5j) = 2-2j
    check(p, 1j, [[0, 2 - 2j], [1, -0.5 + 0.5j]])


def test_dynamic_weights():
    w1 = ct.ss([[-2.0]], [[1.0]], [[4.0]], [[0.0]])  # 4/(s+2)
    w2 = ct.ss([[-3.0]], [[1.0]], [[3.0]], [[1.0]])  # 1 + 3/(s+3)
    w3 = ct.ss([[-1.0]], [[1.0]], [[2.0]], [[0.0]])  # 2/(s+1)
    p = augw(first_order(), w1, w2, w3)
    s = 1j
    g = 0.5 - 0.5j          # 1/(1+j)
    a = 1.6 - 0.8j          # 4/(2+j) = 4(2-j)/5
    b = 1.9 - 0.3j          # 1 + 3(3-j)/10
    c = 1 - 1j              # 2/(1+j)
    expected = [
        [a, -a * g],
        [0, b],
        [0, c * g],
        [1, -g],
    ]
    check(p, s, expected)


def test_transfer_function_inputs():
    p = augw(ct.tf([1], [1, 1]), w1=ct.tf([4], [1, 2]))
    assert isinstance(p, ct.StateSpace)
    g = 0.5 - 0.5j   # 1/(1+j)
    a = 1.6 - 0.8j   # 4/(2+j)
    check(p, 1j, [[a, -a * g], [1, -g]])


def mimo_plant():
    # ny = 2, nu = 3, static so that expected values equal D
    D = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    return ct.ss([], [], [], D), D


def test_mimo_scalar_weights_expand_to_identity():
    g, G = mimo_plant()
    p = augw(g, w1=2, w2=3, w3=4)
    I2, I3 = np.eye(2), np.eye(3)
    Z32, Z22 = np.zeros((3, 2)), np.zeros((2, 2))
    expected = np.block([
        [2 * I2, -2 * G],   # W1 = 2 I_ny, -W1 G
        [Z32, 3 * I3],      # W2 = 3 I_nu
        [Z22, 4 * G],       # W3 G = 4 G
        [I2, -G],
    ])
    assert (p.noutputs, p.ninputs) == (9, 5)  # 2+3+2+2, 2+3
    check(p, 1j, expected)


def test_mimo_rectangular_weights():
    g, G = mimo_plant()
    W1 = np.array([[1.0, 2.0]])                            # 1 x ny
    W2 = np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]])      # 2 x nu
    W3 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])    # 3 x ny
    p = augw(g, *(ct.ss([], [], [], W) for W in (W1, W2, W3)))
    expected = np.block([
        [W1, -W1 @ G],                  # W1 G = [9, 12, 15]
        [np.zeros((2, 2)), W2],
        [np.zeros((3, 2)), W3 @ G],
        [np.eye(2), -G],
    ])
    check(p, 1j, expected)


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_extreme_plant_gain(k):
    p = augw(first_order(gain=k), w1=2, w2=3, w3=4)
    g = k * (0.5 - 0.5j)   # k/(1+j)
    expected = [
        [2, -2 * g],
        [0, 3],
        [0, 4 * g],
        [1, -g],
    ]
    check(p, 1j, expected)


@pytest.mark.parametrize("k", [1e-12, 1e12])
def test_extreme_weights(k):
    p = augw(first_order(), w1=2 * k, w2=3 * k, w3=4 * k)
    g = 0.5 - 0.5j   # 1/(1+j)
    expected = [
        [2 * k, -2 * k * g],
        [0, 3 * k],
        [0, 4 * k * g],
        [1, -g],
    ]
    check(p, 1j, expected)


def test_second_call_with_changed_weight():
    g = first_order()
    augw(g, w1=2)
    p = augw(g, w1=5)
    # 5(0.5-0.5j) = 2.5-2.5j
    check(p, 1j, [[5, -2.5 + 2.5j], [1, -0.5 + 0.5j]])


def test_second_call_with_changed_plant():
    w1 = ct.ss([], [], [], [[2.0]])
    augw(first_order(), w1=w1)
    p = augw(first_order(gain=3.0), w1=w1)
    # G(j) = 3(0.5-0.5j) = 1.5-1.5j; W1 G = 3-3j
    check(p, 1j, [[2, -3 + 3j], [1, -1.5 + 1.5j]])


def test_all_none_raises():
    with pytest.raises(ValueError):
        augw(first_order())
