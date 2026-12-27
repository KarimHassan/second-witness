import numpy as np
import pytest

from control.statefbk import place_varga


def closed_loop_poly(A, B, K):
    return np.poly(np.array(A, dtype=float) - np.array(B, dtype=float) @ np.asarray(K))


def test_documentation_example_gain():
    A = [[-1, -1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [-2, -5])
    # det(sI - A + BK) = (s+1)(s-1+k2) - k1 = s^2 + k2 s + (k2 - 1 - k1)
    # desired (s+2)(s+5) = s^2 + 7s + 10
    # k2 = 7, k1 = 7 - 1 - 10 = -4
    np.testing.assert_allclose(K, [[-4.0, 7.0]], atol=1e-8)


def test_returns_two_dimensional_gain_for_single_input():
    K = place_varga([[0, 1], [0, 0]], [[0], [1]], [-1, -2])
    # one input and two states give a 1 x 2 gain
    assert np.ndim(K) == 2
    assert np.shape(K) == (1, 2)


@pytest.mark.parametrize(
    "poles, expected",
    [
        # double integrator: det = s^2 + k2 s + k1
        # (s+1)(s+2) = s^2 + 3s + 2
        ([-1, -2], [[2.0, 3.0]]),
        # (s+3)^2 = s^2 + 6s + 9
        ([-3, -3], [[9.0, 6.0]]),
        # (s+1-2j)(s+1+2j) = s^2 + 2s + 5
        ([-1 + 2j, -1 - 2j], [[5.0, 2.0]]),
        # (s-1)(s-2) = s^2 - 3s + 2, unstable targets are still targets
        ([1, 2], [[2.0, -3.0]]),
    ],
)
def test_continuous_double_integrator(poles, expected):
    K = place_varga([[0, 1], [0, 0]], [[0], [1]], poles)
    np.testing.assert_allclose(K, expected, atol=1e-8)


def test_discrete_time_gain():
    A = [[1, 1], [0, 1]]
    B = [[0], [1]]
    K = place_varga(A, B, [0.5, 0.2], dtime=True)
    # det(zI - A + BK) = (z-1)(z-1+k2) + k1 = z^2 + (k2-2) z + (1 - k2 + k1)
    # desired (z-0.5)(z-0.2) = z^2 - 0.7z + 0.1
    # k2 = 2 - 0.7 = 1.3, k1 = 0.1 - 1 + 1.3 = 0.4
    np.testing.assert_allclose(K, [[0.4, 1.3]], atol=1e-8)


def test_default_alpha_moves_fast_stable_continuous_poles():
    A = [[-10, 0], [0, -20]]
    B = [[1], [1]]
    K = place_varga(A, B, [-1, -2])
    # k_i = prod_j(a_i - p_j) / (a_i - a_other)
    # k1 = (-10+1)(-10+2) / (-10+20) = 72/10 = 7.2
    # k2 = (-20+1)(-20+2) / (-20+10) = 342/(-10) = -34.2
    np.testing.assert_allclose(K, [[7.2, -34.2]], atol=1e-7)


def test_default_alpha_moves_small_modulus_discrete_poles():
    A = [[0.1, 0], [0, 0.2]]
    B = [[1], [1]]
    K = place_varga(A, B, [0.5, 0.6], dtime=True)
    # k1 = (0.1-0.5)(0.1-0.6) / (0.1-0.2) = 0.2/(-0.1) = -2
    # k2 = (0.2-0.5)(0.2-0.6) / (0.2-0.1) = 0.12/0.1 = 1.2
    np.testing.assert_allclose(K, [[-2.0, 1.2]], atol=1e-8)


@pytest.mark.parametrize(
    "poles",
    [
        [-1, -2, -3],
        [-2, -2, -2],
        [-4, -1 + 1j, -1 - 1j],
    ],
)
def test_multi_input_places_requested_poles(poles):
    A = [[0, 1, 0], [0, 0, 1], [2, -1, 3]]
    B = [[1, 0], [0, 0], [0, 1]]
    K = place_varga(A, B, poles)
    # two inputs and three states give a 2 x 3 gain
    assert np.shape(K) == (2, 3)
    # compare characteristic polynomials, which stay well conditioned
    # when poles are repeated
    np.testing.assert_allclose(
        closed_loop_poly(A, B, K), np.poly(poles), rtol=1e-7, atol=1e-7
    )


def test_continuous_alpha_leaves_eigenvalue_below_alpha():
    A = [[-5, 0], [0, 1]]
    B = [[1], [1]]
    # -5 < alpha = -2 stays; 1 is moved to -3
    K = place_varga(A, B, [-3, -3], alpha=-2)
    # closed loop {-5, -3}: k1 = 0 keeps -5, and 1 - k2 = -3 gives k2 = 4
    np.testing.assert_allclose(K, [[0.0, 4.0]], atol=1e-8)


def test_continuous_alpha_with_all_eigenvalues_below_gives_zero_gain():
    A = [[-5, 0], [0, -6]]
    B = [[1], [1]]
    K = place_varga(A, B, [-1, -1], alpha=-2)
    # both -5 and -6 are below -2, so neither moves: K = [0, 0]
    np.testing.assert_allclose(K, [[0.0, 0.0]], atol=1e-10)


def test_discrete_alpha_leaves_eigenvalue_inside_radius():
    A = [[0.2, 0], [0, 2]]
    B = [[1], [1]]
    # |0.2| < alpha = 0.5 stays; 2 is moved to 0.7
    K = place_varga(A, B, [0.7, 0.7], dtime=True, alpha=0.5)
    # k1 = 0 keeps 0.2, and 2 - k2 = 0.7 gives k2 = 1.3
    np.testing.assert_allclose(K, [[0.0, 1.3]], atol=1e-8)


def test_discrete_alpha_uses_modulus_not_real_part():
    A = [[-0.9, 0], [0, 0.2]]
    B = [[1], [1]]
    # |-0.9| = 0.9 > 0.5 is moved although -0.9 < 0.5; |0.2| < 0.5 stays
    K = place_varga(A, B, [0.3, 0.3], dtime=True, alpha=0.5)
    # -0.9 - k1 = 0.3 gives k1 = -1.2, and k2 = 0 keeps 0.2
    np.testing.assert_allclose(K, [[-1.2, 0.0]], atol=1e-8)


# LOOKS WRONG: "Returns" says A - B K has the eigenvalues given in p, but I would expect an exception for alpha, because eigenvalues left untouched need not appear in p.

# NOT SETTLED: when alpha leaves some eigenvalues untouched, how many values should p contain, and which of them are assigned to the eigenvalues that move?
