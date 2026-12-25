import numpy as np
import pytest

from skrf.mathFunctions import is_positive_definite


def check(mat, expected, **kwargs):
    result = is_positive_definite(mat, **kwargs)
    assert np.ndim(result) == 0
    assert bool(result) is expected


@pytest.mark.parametrize("n", [1, 2, 5])
def test_identity_is_positive_definite(n):
    # x^T I x = sum(x_i^2) > 0 for every nonzero x
    check(np.eye(n), True)


def test_known_tridiagonal_matrix():
    mat = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
    # leading minors: 2; 2*2-1 = 3; 2*(4-1)-(-1)*(-2-0) = 4; all > 0
    check(mat, True)


def test_integer_matrix():
    # leading minors: 4; 4*3-2*2 = 8; both > 0
    check(np.array([[4, 2], [2, 3]]), True)


def test_gram_matrix_of_full_rank_factor():
    lower = np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]])
    # L L^T is positive definite because det(L) = 1*3*6 = 18 != 0
    check(lower @ lower.T, True)


def test_negative_identity():
    # x^T (-I) x = -sum(x_i^2) < 0
    check(-np.eye(3), False)


def test_symmetric_indefinite_with_positive_diagonal():
    # eigenvalues: 1+2 = 3 and 1-2 = -1
    check(np.array([[1.0, 2.0], [2.0, 1.0]]), False)


def test_positive_semidefinite_singular_matrix():
    # eigenvalues: 1+1 = 2 and 1-1 = 0, so not strictly positive
    check(np.array([[1.0, 1.0], [1.0, 1.0]]), False)


def test_nonsymmetric_matrix_with_default_tolerance():
    # |0.5 - 0.0| = 0.5, so the matrix is not symmetric
    check(np.array([[2.0, 0.5], [0.0, 2.0]]), False)


def test_upper_triangle_asymmetry_is_detected():
    # |0.0 - 5.0| = 5, so the matrix is not symmetric
    check(np.array([[2.0, 0.0], [5.0, 2.0]]), False)


def test_asymmetry_within_tolerance_is_accepted():
    # asymmetry 1e-6 < tol 1e-3; determinant is about 4-1 = 3 > 0
    mat = np.array([[2.0, 1.0 + 1e-6], [1.0, 2.0]])
    check(mat, True, tol=1e-3)


def test_asymmetry_above_tolerance_is_rejected():
    # asymmetry 1e-2 > tol 1e-3
    mat = np.array([[2.0, 1.01], [1.0, 2.0]])
    check(mat, False, tol=1e-3)


def test_tolerance_is_absolute_for_large_entries():
    # asymmetry (1e6+1) - 1e6 = 1 > tol 1e-3, whatever the size of the entries
    mat = np.array([[2e6, 1e6 + 1.0], [1e6, 2e6]])
    check(mat, False, tol=1e-3)


def test_input_is_not_modified():
    mat = np.array([[4.0, 2.0], [2.0, 3.0]])
    original = mat.copy()
    is_positive_definite(mat)
    np.testing.assert_array_equal(mat, original)


# LOOKS WRONG: the matrix must be "symmetric", I would expect "Hermitian" (as in the referenced is_Hermitian), because complex Hermitian positive definite matrices need not be symmetric and Cholesky applies to Hermitian matrices.
# LOOKS WRONG: the return is documented as "bool or array of bool", but the signature says bool, and no input that would produce an array is described.

# NOT SETTLED: for a stack of matrices such as shape (nfreq, n, n), should the result be one bool per matrix or a single bool for the whole stack?
