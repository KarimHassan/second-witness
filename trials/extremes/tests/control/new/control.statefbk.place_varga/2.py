import numpy as np
import pytest

from control.statefbk import place_varga

pytest.importorskip("slycot")


def sorted_eigs(A, B, K):
    closed = np.asarray(A, float) - np.asarray(B, float) @ np.asarray(K)
    return np.sort_complex(np.linalg.eigvals(closed))


def test_documented_example():
    A = [[-1, -1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [-2, -5])
    # det(sI - A + BK) = s^2 + k2*s + (k2 - 1 - k1)
    # target (s+2)(s+5) = s^2 + 7s + 10: k2 = 7, k1 = 7 - 1 - 10 = -4
    assert np.shape(K) == (1, 2)
    np.testing.assert_allclose(K, [[-4, 7]], rtol=1e-8)


def test_repeated_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    K = place_varga(A, B, [-3, -3])
    # s^2 + k2*s + k1 = (s+3)^2 = s^2 + 6s + 9
    np.testing.assert_allclose(K, [[9, 6]], rtol=1e-8)


def test_complex_conjugate_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    K = place_varga(A, B, [-1 + 2j, -1 - 2j])
    # (s+1)^2 + 2^2 = s^2 + 2s + 5
    assert np.isrealobj(K)
    np.testing.assert_allclose(K, [[5, 2]], rtol=1e-8)


def test_multiple_inputs():
    A = [[0, 1, 0], [0, 0, 1], [1, 2, 3]]
    B = [[1, 0], [0, 0], [0, 1]]
    K = place_varga(A, B, [-3, -1, -2])
    # K is not unique with two inputs, so check the eigenvalues it produces
    assert np.shape(K) == (2, 3)
    np.testing.assert_allclose(sorted_eigs(A, B, K), [-3, -2, -1], rtol=1e-6)


def test_default_alpha_moves_very_stable_poles():
    A = [[-100, 0], [0, -200]]
    B = [[1], [1]]
    K = place_varga(A, B, [-1, -2])
    # det = (s+100)(s+200) + k1(s+200) + k2(s+100), target (s+1)(s+2)
    # s=-100: 100*k1 = (-99)(-98) = 9702, so k1 = 97.02
    # s=-200: -100*k2 = (-199)(-198) = 39402, so k2 = -394.02
    np.testing.assert_allclose(K, [[97.02, -394.02]], rtol=1e-8)


def test_continuous_alpha_keeps_poles_left_of_alpha():
    A = [[-10, 0], [0, 1]]
    B = [[1], [1]]
    K = place_varga(A, B, [-2, -2], alpha=-5)
    # -10 < alpha stays; 1 moves to -2
    # det = (s+10)(s-1) + k1(s-1) + k2(s+10)
    # s=-10: -11*k1 = 0; s=-2: (8)(-3) + 8*k2 = 0, so k2 = 3
    np.testing.assert_allclose(K, [[0, 3]], rtol=1e-8, atol=1e-10)


def test_discrete_default_alpha_moves_all_poles():
    A = [[0.1, 0], [0, 0.2]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.5, 0.6], dtime=True)
    # det = (z-0.1)(z-0.2) + k1(z-0.2) + k2(z-0.1), target (z-0.5)(z-0.6)
    # z=0.1: -0.1*k1 = (-0.4)(-0.5) = 0.2, so k1 = -2
    # z=0.2: 0.1*k2 = (-0.3)(-0.4) = 0.12, so k2 = 1.2
    np.testing.assert_allclose(K, [[-2, 1.2]], rtol=1e-8)


def test_discrete_alpha_uses_modulus():
    A = [[-2, 0], [0, 0.1]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.3, 0.3], dtime=True, alpha=0.5)
    # |0.1| < alpha stays; |-2| > alpha moves to 0.3
    # det = (z+2)(z-0.1) + k1(z-0.1) + k2(z+2)
    # z=0.1: 2.1*k2 = 0; z=0.3: (2.3)(0.2) + 0.2*k1 = 0, so k1 = -2.3
    np.testing.assert_allclose(K, [[-2.3, 0]], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("b", [1e-12, 1e12])
def test_input_units_scale_gain(b):
    A = [[0, 1], [0, 0]]
    B = [[0], [b]]
    K = place_varga(A, B, [-1, -2])
    # s^2 + b*k2*s + b*k1 = s^2 + 3s + 2, so k1 = 2/b, k2 = 3/b
    np.testing.assert_allclose(K, [[2 / b, 3 / b]], rtol=1e-6)


@pytest.mark.parametrize("w", [1e-12, 1e12])
def test_scalar_time_units(w):
    K = place_varga([[w]], [[1.0]], [-2 * w])
    # w - k = -2w, so k = 3w
    np.testing.assert_allclose(K, [[3 * w]], rtol=1e-6)


def test_second_call_with_new_poles():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    K1 = place_varga(A, B, [-1, -2])
    K2 = place_varga(A, B, [-4, -5])
    # (s+1)(s+2) = s^2 + 3s + 2
    np.testing.assert_allclose(K1, [[2, 3]], rtol=1e-8)
    # (s+4)(s+5) = s^2 + 9s + 20
    np.testing.assert_allclose(K2, [[20, 9]], rtol=1e-8)


def test_second_call_after_changing_A_in_place():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    place_varga(A, B, [-1, -2])
    A[1, 0] = 4.0
    K = place_varga(A, B, [-1, -2])
    # s^2 + k2*s + (k1 - 4) = s^2 + 3s + 2, so k1 = 6, k2 = 3
    np.testing.assert_allclose(K, [[6, 3]], rtol=1e-8)


def test_second_call_with_default_alpha():
    A = np.array([[-10.0, 0.0], [0.0, 1.0]])
    B = np.array([[1.0], [1.0]])
    place_varga(A, B, [-2, -2], alpha=-5)
    K = place_varga(A, B, [-2, -3])
    # det = (s+10)(s-1) + k1(s-1) + k2(s+10), target (s+2)(s+3)
    # s=-10: -11*k1 = 56, so k1 = -56/11
    # s=1: 11*k2 = 12, so k2 = 12/11
    np.testing.assert_allclose(K, [[-56 / 11, 12 / 11]], rtol=1e-8)


def test_second_call_with_changed_dtime():
    A = np.array([[-2.0, 0.0], [0.0, 0.1]])
    B = np.array([[1.0], [1.0]])
    place_varga(A, B, [0.3, 0.3], dtime=True, alpha=0.5)
    K = place_varga(A, B, [-1, -1], dtime=False, alpha=0.0)
    # -2 < 0 stays; 0.1 moves to -1
    # det = (s+2)(s-0.1) + k1(s-0.1) + k2(s+2)
    # s=-2: -2.1*k1 = 0; s=-1: (1)(-1.1) + 1*k2 = 0, so k2 = 1.1
    np.testing.assert_allclose(K, [[0, 1.1]], rtol=1e-8, atol=1e-10)


# LOOKS WRONG: "Returns" says A - B K has the eigenvalues given in p, but `alpha` says some open-loop eigenvalues are left untouched; expected the guarantee to cover only the moved ones, with the rest kept from A.

# NOT SETTLED: the length and use of p when alpha retains eigenvalues; should p list only the moved poles or all n, and if more are given than needed, which are used?
