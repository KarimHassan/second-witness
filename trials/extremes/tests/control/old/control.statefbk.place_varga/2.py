import numpy as np
import pytest

from control.statefbk import place_varga


def assert_eigenvalues(A, B, K, expected, tol=1e-8):
    closed = np.asarray(A, dtype=float) - np.asarray(B, dtype=float) @ np.asarray(K)
    remaining = list(np.linalg.eigvals(closed))
    assert len(remaining) == len(expected)
    for pole in expected:
        index = int(np.argmin([abs(value - pole) for value in remaining]))
        assert remaining[index] == pytest.approx(pole, abs=tol)
        remaining.pop(index)


def test_documented_example():
    A = [[-1, -1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [-2, -5])
    # A - BK = [[-1, -1], [-k1, 1 - k2]]
    # char. poly: s^2 + k2 s + (k2 - 1 - k1) = (s+2)(s+5) = s^2 + 7s + 10
    # k2 = 7, k1 = 7 - 1 - 10 = -4
    np.testing.assert_allclose(K, [[-4, 7]], atol=1e-8)
    assert_eigenvalues(A, B, K, [-2, -5])


def test_complex_conjugate_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    p = [-1 + 1j, -1 - 1j]
    K = place_varga(A, B, p)
    # s^2 + k2 s + k1 = (s+1-j)(s+1+j) = s^2 + 2s + 2
    np.testing.assert_allclose(K, [[2, 2]], atol=1e-8)
    assert_eigenvalues(A, B, K, p)


def test_repeated_poles():
    A = [[0, 1], [0, 0]]
    B = [[0], [1]]
    K = place_varga(A, B, [-3, -3])
    # s^2 + k2 s + k1 = (s+3)^2 = s^2 + 6s + 9
    np.testing.assert_allclose(K, [[9, 6]], atol=1e-7)


def test_multi_input_gain_shape_and_eigenvalues():
    A = [[0, 1, 0], [0, 0, 1], [1, 2, 3]]
    B = [[1, 0], [0, 0], [0, 1]]
    p = [-1, -2, -3]
    K = place_varga(A, B, p)
    # K maps 3 states to 2 inputs; the gain is not unique, so check eigenvalues
    assert np.shape(K) == (2, 3)
    assert np.isrealobj(K)
    assert_eigenvalues(A, B, K, p, tol=1e-7)


def test_default_alpha_moves_fast_continuous_poles():
    A = [[-10, 0], [0, -20]]
    B = [[1], [1]]
    K = place_varga(A, B, [-1, -2])
    # char. poly: s^2 + (30 + k1 + k2) s + (200 + 20 k1 + 10 k2) = s^2 + 3s + 2
    # k1 + k2 = -27, 20 k1 + 10 k2 = -198  ->  k1 = 7.2, k2 = -34.2
    np.testing.assert_allclose(K, [[7.2, -34.2]], atol=1e-7)
    assert_eigenvalues(A, B, K, [-1, -2])


def test_discrete_time_placement():
    A = [[1, 1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [0.5, 0.2], dtime=True)
    # char. poly: z^2 + (k2 - 2) z + (1 - k2 + k1) = z^2 - 0.7z + 0.1
    # k2 = 1.3, k1 = 0.1 - 1 + 1.3 = 0.4
    np.testing.assert_allclose(K, [[0.4, 1.3]], atol=1e-8)
    assert_eigenvalues(A, B, K, [0.5, 0.2])


def test_default_alpha_moves_small_discrete_poles():
    A = [[0.1, 0], [0, 0.2]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.5, 0.6], dtime=True)
    # char. poly: z^2 + (k1 + k2 - 0.3) z + (0.02 - 0.2 k1 - 0.1 k2)
    #           = z^2 - 1.1z + 0.3
    # k1 + k2 = -0.8, 2 k1 + k2 = -2.8  ->  k1 = -2, k2 = 1.2
    np.testing.assert_allclose(K, [[-2, 1.2]], atol=1e-8)
    assert_eigenvalues(A, B, K, [0.5, 0.6])


def test_continuous_alpha_keeps_poles_left_of_alpha():
    A = [[-5, 0], [0, 1]]
    B = [[1], [1]]
    K = place_varga(A, B, [-3], alpha=-2)
    # -5 < alpha stays; 1 moves to -3
    # k1 = 0 keeps -5, then 1 - k2 = -3  ->  k2 = 4
    np.testing.assert_allclose(K, [[0, 4]], atol=1e-8)
    assert_eigenvalues(A, B, K, [-5, -3])


def test_discrete_alpha_keeps_poles_inside_radius():
    A = [[0.1, 0], [0, 2]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.7], dtime=True, alpha=0.5)
    # |0.1| < 0.5 stays; 2 moves to 0.7
    # k1 = 0, 2 - k2 = 0.7  ->  k2 = 1.3
    np.testing.assert_allclose(K, [[0, 1.3]], atol=1e-8)
    assert_eigenvalues(A, B, K, [0.1, 0.7])


def test_discrete_alpha_uses_modulus_not_real_part():
    A = [[-0.9, 0], [0, 0.1]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.3], dtime=True, alpha=0.5)
    # |-0.9| = 0.9 > 0.5 moves to 0.3; |0.1| < 0.5 stays
    # k2 = 0, -0.9 - k1 = 0.3  ->  k1 = -1.2
    np.testing.assert_allclose(K, [[-1.2, 0]], atol=1e-8)
    assert_eigenvalues(A, B, K, [0.3, 0.1])


# LOOKS WRONG: "Returns: Gain such that A - B K has eigenvalues given in p", I would expect an exception for alpha, because eigenvalues that alpha leaves untouched stay in A - B K whether or not they are in p.

# NOT SETTLED: the length of p when alpha protects some eigenvalues; should p list only the movable ones or all n, and if it has extra entries, which are used?
