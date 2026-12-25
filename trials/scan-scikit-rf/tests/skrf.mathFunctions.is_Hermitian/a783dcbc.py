import numpy as np
import pytest

from skrf.mathFunctions import is_Hermitian

# Hermitian means mat[i, j] == conj(mat[j, i]) for all i, j.


def check(mat, expected, **kwargs):
    res = is_Hermitian(mat, **kwargs)
    assert isinstance(res, (bool, np.bool_))
    assert bool(res) is expected


def test_identity_is_hermitian():
    # conj(I).T = I
    check(np.eye(3, dtype=complex), True)


def test_real_symmetric_is_hermitian():
    # a01 = a10 = 2, and conj(2) = 2
    check(np.array([[1.0, 2.0], [2.0, 3.0]]), True)


def test_real_nonsymmetric_is_not_hermitian():
    # a01 = 2, conj(a10) = 4
    check(np.array([[1.0, 2.0], [4.0, 3.0]]), False)


def test_complex_hermitian():
    # a01 = 2+1j = conj(2-1j); diagonal is real
    check(np.array([[1, 2 + 1j], [2 - 1j, 3]]), True)


def test_complex_symmetric_is_not_hermitian():
    # a01 = 2+1j, conj(a10) = 2-1j
    check(np.array([[1, 2 + 1j], [2 + 1j, 3]]), False)


def test_imaginary_diagonal_is_not_hermitian():
    # a00 = 1j, conj(a00) = -1j
    check(np.array([[1j, 0], [0, 1]]), False)


def test_anti_hermitian_is_not_hermitian():
    # conj(mat).T = -mat
    check(np.array([[1j, 1 + 1j], [-1 + 1j, 2j]]), False)


def test_larger_constructed_hermitian():
    rng = np.random.default_rng(0)
    a = rng.integers(-5, 6, (5, 5)) + 1j * rng.integers(-5, 6, (5, 5))
    # (a + a^H)^H = a^H + a
    check(a + a.conj().T, True)


def test_single_bad_element_in_larger_matrix():
    mat = np.eye(5, dtype=complex)
    # a41 = 1, conj(a14) = 0
    mat[4, 1] = 1
    check(mat, False)


def test_one_by_one_real():
    # conj(2) = 2
    check(np.array([[2 + 0j]]), True)


def test_one_by_one_complex():
    # conj(2+1j) = 2-1j, which differs from 2+1j
    check(np.array([[2 + 1j]]), False)


@pytest.mark.parametrize("delta", [1e-4, -1e-4, 1e-4j, -1e-4j])
def test_deviation_within_tolerance(delta):
    mat = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    mat[0, 1] += delta
    # |deviation| = 1e-4 < tol = 1e-2
    check(mat, True, tol=1e-2)


@pytest.mark.parametrize("delta", [0.1, -0.1, 0.1j, -0.1j])
def test_deviation_outside_tolerance(delta):
    mat = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    mat[0, 1] += delta
    # |deviation| = 0.1 > tol = 1e-2
    check(mat, False, tol=1e-2)


def test_tolerance_is_absolute_not_relative_for_large_values():
    mat = np.array([[1.0, 1e8], [1e8 + 10, 1.0]])
    # absolute deviation 10 > 1e-2, although relative deviation is 10/1e8 = 1e-7
    check(mat, False, tol=1e-2)


def test_tolerance_is_absolute_not_relative_for_small_values():
    mat = np.array([[1.0, 1e-6], [3e-6, 1.0]])
    # absolute deviation 2e-6 < 1e-2, although relative deviation is about 2/3
    check(mat, True, tol=1e-2)


def test_non_square_is_not_hermitian():
    # conj transpose of a 2x3 matrix is 3x2, so they cannot be equal
    check(np.ones((2, 3)), False)


def test_input_is_not_modified():
    mat = np.array([[1, 2 + 1j], [2 - 1j, 3]])
    original = mat.copy()
    is_Hermitian(mat)
    np.testing.assert_array_equal(mat, original)


# NOT SETTLED: "Absolute tolerance" does not say what it bounds; is it each element of mat - mat^H, or a norm of that difference?
# NOT SETTLED: "mat" does not say whether stacks such as (nfreq, n, n) are accepted; should they give one boolean for the whole stack, or be rejected?
