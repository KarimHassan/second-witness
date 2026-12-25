import numpy as np
import pytest

from skrf.mathFunctions import null


def check_null_space(A, N, expected):
    """N's columns must be a basis of the space spanned by expected's columns."""
    A = np.asarray(A)
    N = np.asarray(N)
    expected = np.asarray(expected)
    n, k = expected.shape

    assert N.shape == (n, k)
    np.testing.assert_allclose(A @ N, np.zeros((A.shape[0], k)), atol=1e-10)
    assert np.linalg.matrix_rank(N, tol=1e-8) == k
    # Appending the expected vectors must not enlarge the span.
    assert np.linalg.matrix_rank(np.hstack([N, expected]), tol=1e-8) == k


def test_zero_last_row_and_column():
    A = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0]])
    # x1 = 0, x2 = 0, x3 free -> (0, 0, 1)
    expected = np.array([[0.0], [0.0], [1.0]])
    check_null_space(A, null(A), expected)


def test_square_rank_one_default_eps():
    A = np.array([[1.0, 1.0],
                  [1.0, 1.0]])
    # x1 + x2 = 0 -> (1, -1)
    expected = np.array([[1.0], [-1.0]])
    check_null_space(A, null(A), expected)


def test_wide_single_row():
    A = np.array([[1.0, 2.0, 3.0]])
    # x1 + 2*x2 + 3*x3 = 0, nullity = 3 - 1 = 2
    # (-2, 1, 0): -2 + 2 + 0 = 0
    # (-3, 0, 1): -3 + 0 + 3 = 0
    expected = np.array([[-2.0, -3.0],
                         [1.0, 0.0],
                         [0.0, 1.0]])
    check_null_space(A, null(A), expected)


def test_wide_full_row_rank():
    A = np.array([[1.0, 0.0, 1.0],
                  [0.0, 1.0, 1.0]])
    # x1 = -x3, x2 = -x3 -> (-1, -1, 1)
    expected = np.array([[-1.0], [-1.0], [1.0]])
    check_null_space(A, null(A), expected)


def test_tall_rank_deficient():
    A = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 6.0]])
    # every row is a multiple of (1, 2): x1 + 2*x2 = 0 -> (-2, 1)
    expected = np.array([[-2.0], [1.0]])
    check_null_space(A, null(A, eps=1e-10), expected)


def test_square_rank_two():
    A = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0],
                  [7.0, 8.0, 9.0]])
    # (1, -2, 1): 1-4+3 = 0, 4-10+6 = 0, 7-16+9 = 0
    expected = np.array([[1.0], [-2.0], [1.0]])
    check_null_space(A, null(A, eps=1e-10), expected)


def test_complex_matrix():
    A = np.array([[1.0, 1.0j]])
    # x1 + 1j*x2 = 0; with x2 = 1, x1 = -1j
    expected = np.array([[-1.0j], [1.0]])
    check_null_space(A, null(A), expected)


def test_array_like_input():
    A = [[1.0, 0.0],
         [0.0, 0.0]]
    # x1 = 0, x2 free -> (0, 1)
    expected = np.array([[0.0], [1.0]])
    check_null_space(A, null(A), expected)


@pytest.mark.parametrize("A", [
    np.eye(3),
    np.array([[2.0, 1.0], [1.0, 1.0]]),  # det = 2*1 - 1*1 = 1
    np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),  # column rank 2
])
def test_full_column_rank_has_trivial_null_space(A):
    # nullity = n - rank = 0, so there are no basis vectors
    N = np.asarray(null(A))
    assert N.size == 0


def test_input_not_modified():
    A = np.array([[1.0, 2.0, 3.0]])
    original = A.copy()
    null(A)
    # computing a null space does not change A
    np.testing.assert_array_equal(A, original)


# LOOKS WRONG: the default eps=1e-15 is stated, I would expect a looser or scale-aware tolerance (the cited cookbook uses atol=1e-13), because round-off in an exactly rank-deficient matrix with large entries can exceed 1e-15 and hide null vectors.

# NOT SETTLED: eps has no description; is it an absolute threshold on the singular values or one relative to the largest singular value?
# NOT SETTLED: the form of the basis is not stated; must the returned columns be orthonormal, or is any basis of the null space acceptable?
