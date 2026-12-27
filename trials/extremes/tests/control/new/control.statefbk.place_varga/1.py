import numpy as np
import pytest

from control.statefbk import place_varga


def assert_eigs(A, B, K, expected, rtol=1e-8):
    closed = np.asarray(A, float) - np.asarray(B, float) @ np.asarray(K, float)
    got = np.sort_complex(np.linalg.eigvals(closed))
    want = np.sort_complex(np.asarray(expected, complex))
    np.testing.assert_allclose(got, want, rtol=rtol, atol=0)


def assert_gain(K, expected, rtol=1e-8):
    K = np.asarray(K)
    assert K.shape == np.shape(expected)
    np.testing.assert_allclose(K, expected, rtol=rtol, atol=0)


def test_documented_example_gain():
    A = [[-1, -1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [-2, -5])
    # A - BK = [[-1, -1], [-k1, 1 - k2]]
    # det(sI - A + BK) = s^2 + k2 s + (k2 - 1 - k1)
    # (s+2)(s+5) = s^2 + 7s + 10, so k2 = 7, k1 = 7 - 1 - 10 = -4
    assert_gain(K, [[-4.0, 7.0]])


def test_complex_conjugate_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    K = place_varga(A, B, [-1 + 2j, -1 - 2j])
    # s^2 + k2 s + k1 = (s+1)^2 + 2^2 = s^2 + 2s + 5
    assert_gain(K, [[5.0, 2.0]])
    assert np.isrealobj(K)


def test_repeated_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    K = place_varga(A, B, [-2, -2])
    # s^2 + k2 s + k1 = (s+2)^2 = s^2 + 4s + 4
    assert_gain(K, [[4.0, 4.0]])


def test_discrete_time_gain():
    A = [[1, 1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [0.5, 0.2], dtime=True)
    # det(zI - A + BK) = z^2 + (k2 - 2) z + (1 - k2 + k1)
    # (z-0.5)(z-0.2) = z^2 - 0.7z + 0.1
    # k2 = 2 - 0.7 = 1.3, k1 = 0.1 - 1 + 1.3 = 0.4
    assert_gain(K, [[0.4, 1.3]])


def test_multi_input_eigenvalues_and_shape():
    A = [[0, 1, 0], [0, 0, 1], [1, 2, 3]]
    B = [[1, 0], [0, 0], [0, 1]]
    p = [-1, -2, -3]
    K = place_varga(A, B, p)
    # K is not unique with two inputs: m x n = 2 x 3, eigenvalues equal p
    assert np.shape(K) == (2, 3)
    assert_eigs(A, B, K, p)


def test_default_alpha_moves_very_stable_pole_continuous():
    A = [[-100, 0], [0, 1]]
    B = [[1], [1]]
    p = [-2, -3]
    K = place_varga(A, B, p)
    # By default all poles are placed, including the one at -100
    assert_eigs(A, B, K, p)


def test_default_alpha_moves_small_modulus_pole_discrete():
    A = [[0.01, 0], [0, 2]]
    B = [[1], [1]]
    p = [0.5, 0.6]
    K = place_varga(A, B, p, dtime=True)
    # By default all poles are placed, including the one at 0.01
    assert_eigs(A, B, K, p)


def test_alpha_continuous_keeps_pole_left_of_alpha():
    A = [[-5, 0], [0, 1]]
    B = [[1], [1]]
    K = place_varga(A, B, [-3], alpha=-2)
    # -5 < alpha = -2 stays; 1 is moved to -3
    assert_eigs(A, B, K, [-5, -3])


def test_alpha_discrete_uses_modulus():
    A = [[-0.2, 0], [0, -2]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.4], dtime=True, alpha=0.5)
    # |-0.2| = 0.2 < 0.5 stays; |-2| = 2 > 0.5 is moved to 0.4
    # (-2 has real part below alpha, but its modulus is not)
    assert_eigs(A, B, K, [-0.2, 0.4])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_time_unit_scaling_of_dynamics(s):
    A = s * np.array([[-1.0, -1.0], [0.0, 1.0]])
    B = np.array([[0.0], [1.0]])
    K = place_varga(A, B, [-2 * s, -5 * s])
    # det = l^2 + k2 l + (s k2 - s^2 - s k1) = l^2 + 7s l + 10 s^2
    # k2 = 7s, k1 = (7 s^2 - s^2 - 10 s^2) / s = -4s
    assert_gain(K, [[-4 * s, 7 * s]], rtol=1e-6)


def test_very_large_input_matrix_gives_very_small_gain():
    A = [[0, 1], [0, 0]]
    B = [[0], [1e12]]
    K = place_varga(A, B, [-1, -3])
    # s^2 + 1e12 k2 s + 1e12 k1 = s^2 + 4s + 3
    # k1 = 3 / 1e12 = 3e-12, k2 = 4 / 1e12 = 4e-12
    assert_gain(K, [[3e-12, 4e-12]], rtol=1e-6)


def test_very_small_input_matrix_gives_very_large_gain():
    A = [[0, 1], [0, 0]]
    B = [[0], [1e-12]]
    K = place_varga(A, B, [-1, -3])
    # s^2 + 1e-12 k2 s + 1e-12 k1 = s^2 + 4s + 3
    # k1 = 3 / 1e-12 = 3e12, k2 = 4 / 1e-12 = 4e12
    assert_gain(K, [[3e12, 4e12]], rtol=1e-6)


def test_second_call_with_new_poles():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    K1 = place_varga(A, B, [-1, -3])
    # (s+1)(s+3) = s^2 + 4s + 3
    assert_gain(K1, [[3.0, 4.0]])
    K2 = place_varga(A, B, [-4, -5])
    # (s+4)(s+5) = s^2 + 9s + 20
    assert_gain(K2, [[20.0, 9.0]])


def test_second_call_after_changing_A_in_place():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    place_varga(A, B, [-1, -3])
    A[1, 0] = 2.0
    K = place_varga(A, B, [-1, -3])
    # A - BK = [[0, 1], [2 - k1, -k2]]: s^2 + k2 s + (k1 - 2)
    # = s^2 + 4s + 3, so k1 = 5, k2 = 4
    assert_gain(K, [[5.0, 4.0]])


def test_second_call_with_alpha_added():
    A = np.array([[-5.0, 0.0], [0.0, 1.0]])
    B = np.array([[1.0], [1.0]])
    K1 = place_varga(A, B, [-2, -3])
    assert_eigs(A, B, K1, [-2, -3])
    K2 = place_varga(A, B, [-3], alpha=-2)
    # -5 < -2 stays; 1 is moved to -3
    assert_eigs(A, B, K2, [-5, -3])


# NOT SETTLED: with `alpha` keeping some eigenvalues, p may hold more values than there are eigenvalues to move; which values of p are then used, and is such a p accepted?
