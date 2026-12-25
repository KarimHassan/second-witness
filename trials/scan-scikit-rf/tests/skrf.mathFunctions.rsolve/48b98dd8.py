import numpy as np
import pytest

from skrf.mathFunctions import rsolve


def test_single_frequency_hand_computed():
    A = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    B = np.array([[[5.0, 6.0], [7.0, 8.0]]])
    # det(A) = 1*4 - 2*3 = -2, inv(A) = [[-2, 1], [1.5, -0.5]]
    # row 0: [5*-2 + 6*1.5, 5*1 + 6*-0.5] = [-1, 2]
    # row 1: [7*-2 + 8*1.5, 7*1 + 8*-0.5] = [-2, 3]
    expected = np.array([[[-1.0, 2.0], [-2.0, 3.0]]])

    x = rsolve(A, B)

    assert x.shape == expected.shape
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)


def test_each_frequency_solved_independently():
    A = np.array([
        [[1.0, 2.0], [3.0, 4.0]],
        [[2.0, 0.0], [0.0, 4.0]],
    ])
    B = np.array([
        [[5.0, 6.0], [7.0, 8.0]],
        [[2.0, 4.0], [6.0, 8.0]],
    ])
    expected = np.array([
        # [5*-2 + 6*1.5, 5*1 + 6*-0.5], [7*-2 + 8*1.5, 7*1 + 8*-0.5]
        [[-1.0, 2.0], [-2.0, 3.0]],
        # columns divided by 2 and 4: [2/2, 4/4], [6/2, 8/4]
        [[1.0, 1.0], [3.0, 2.0]],
    ])

    x = rsolve(A, B)

    assert x.shape == expected.shape
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)


def test_complex_uses_no_conjugation():
    A = np.array([[[1, 1j], [0, 1]]], dtype=complex)
    B = np.array([[[1, 2], [3, 4]]], dtype=complex)
    # inv(A) = [[1, -1j], [0, 1]]
    # row 0: [1*1 + 2*0, 1*-1j + 2*1] = [1, 2 - 1j]
    # row 1: [3*1 + 4*0, 3*-1j + 4*1] = [3, 4 - 3j]
    expected = np.array([[[1, 2 - 1j], [3, 4 - 3j]]], dtype=complex)

    x = rsolve(A, B)

    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)


def test_one_port():
    A = np.array([[[2.0 + 0j]], [[1j]]])
    B = np.array([[[6.0 + 0j]], [[3.0 + 0j]]])
    # 6 / 2 = 3, 3 / 1j = -3j
    expected = np.array([[[3.0 + 0j]], [[-3j]]])

    x = rsolve(A, B)

    assert x.shape == expected.shape
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)


def test_identity_A_returns_B():
    B = np.arange(18, dtype=float).reshape(2, 3, 3)
    A = np.tile(np.eye(3), (2, 1, 1))
    # x @ I = B, so x = B
    np.testing.assert_allclose(rsolve(A, B), B, rtol=1e-12, atol=1e-12)


def test_B_equal_A_returns_identity():
    A = np.array([[[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]]])
    # x @ A = A, so x = I
    expected = np.eye(3)[np.newaxis]

    np.testing.assert_allclose(rsolve(A, A.copy()), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("nfreqs, nports", [(1, 2), (3, 3), (7, 4), (5, 8)])
def test_random_complex_satisfies_equation_and_matches_inverse(nfreqs, nports):
    rng = np.random.default_rng(1234)
    shape = (nfreqs, nports, nports)
    # diagonal shift of 4*nports keeps A well conditioned
    A = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    A = A + 4 * nports * np.eye(nports)
    B = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    x = rsolve(A, B)

    assert x.shape == shape
    # defining equation: x @ A = B
    np.testing.assert_allclose(x @ A, B, rtol=1e-10, atol=1e-10)
    # documented equivalence: x = B @ inv(A)
    np.testing.assert_allclose(x, B @ np.linalg.inv(A), rtol=1e-10, atol=1e-10)
