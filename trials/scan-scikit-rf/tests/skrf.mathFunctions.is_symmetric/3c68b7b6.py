import numpy as np
import pytest

from skrf.mathFunctions import is_symmetric


def check(result, expected):
    # A single 2-D matrix has a single yes/no answer.
    assert np.ndim(result) == 0
    assert bool(result) is expected


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_identity_is_symmetric(n):
    # I[i, j] = I[j, i] for every i, j -> True
    check(is_symmetric(np.eye(n)), True)


def test_real_symmetric_matrix():
    mat = np.array([[1.0, 2.0, 3.0],
                    [2.0, 4.0, 5.0],
                    [3.0, 5.0, 6.0]])
    # (0,1): 2 = 2, (0,2): 3 = 3, (1,2): 5 = 5 -> True
    check(is_symmetric(mat), True)


@pytest.mark.parametrize("i, j", [(0, 1), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)])
def test_single_asymmetric_element_is_detected(i, j):
    mat = np.ones((3, 3))
    mat[i, j] = 2.0
    # |mat[i, j] - mat[j, i]| = |2 - 1| = 1 -> False
    check(is_symmetric(mat), False)


def test_skew_symmetric_is_not_symmetric():
    mat = np.array([[0.0, 1.0],
                    [-1.0, 0.0]])
    # |1 - (-1)| = 2 -> False
    check(is_symmetric(mat), False)


def test_complex_symmetric_matrix():
    mat = np.array([[1 + 1j, 2 - 3j],
                    [2 - 3j, 4 + 5j]])
    # mat[0, 1] = mat[1, 0] = 2 - 3j -> True
    check(is_symmetric(mat), True)


def test_hermitian_but_not_symmetric():
    mat = np.array([[1 + 0j, 2 + 3j],
                    [2 - 3j, 4 + 0j]])
    # symmetry uses the transpose: |(2 + 3j) - (2 - 3j)| = |6j| = 6 -> False
    check(is_symmetric(mat), False)


def test_difference_within_explicit_tolerance():
    mat = np.array([[0.0, 1.00],
                    [1.01, 0.0]])
    # |1.00 - 1.01| = 0.01 < 0.1 -> True
    check(is_symmetric(mat, tol=0.1), True)


def test_difference_outside_explicit_tolerance():
    mat = np.array([[0.0, 1.0],
                    [1.5, 0.0]])
    # |1.0 - 1.5| = 0.5 > 0.1 -> False
    check(is_symmetric(mat, tol=0.1), False)


def test_negative_difference_outside_tolerance():
    mat = np.array([[0.0, 1.5],
                    [1.0, 0.0]])
    # |1.5 - 1.0| = 0.5 > 0.1 -> False
    check(is_symmetric(mat, tol=0.1), False)


def test_complex_difference_within_tolerance():
    mat = np.array([[0, 1 + 1.00j],
                    [1 + 1.01j, 0]])
    # |1.00j - 1.01j| = 0.01 < 0.1 -> True
    check(is_symmetric(mat, tol=0.1), True)


def test_imaginary_difference_outside_tolerance():
    mat = np.array([[0, 1 + 1j],
                    [1 + 2j, 0]])
    # |1j - 2j| = 1 > 0.1 -> False
    check(is_symmetric(mat, tol=0.1), False)


def test_tolerance_is_absolute_for_large_values():
    mat = np.array([[0.0, 1e9],
                    [1e9 + 10.0, 0.0]])
    # absolute difference = 10 > 1; relative difference 10 / 1e9 = 1e-8 is irrelevant -> False
    check(is_symmetric(mat, tol=1.0), False)


def test_tolerance_is_absolute_for_small_values():
    mat = np.array([[0.0, 1e-9],
                    [3e-9, 0.0]])
    # absolute difference = 2e-9 < 1e-6, although the values differ by a factor of 3 -> True
    check(is_symmetric(mat, tol=1e-6), True)


def test_default_tolerance_rejects_large_difference_between_large_values():
    mat = np.array([[0.0, 1e9],
                    [1e9 + 10.0, 0.0]])
    # absolute difference = 10, far above an "almost zero" tolerance -> False
    check(is_symmetric(mat), False)


def test_input_is_not_modified():
    mat = np.array([[1.0, 2.0],
                    [3.0, 4.0]])
    original = mat.copy()
    # |2 - 3| = 1 -> False, and testing a matrix should leave it unchanged
    check(is_symmetric(mat), False)
    np.testing.assert_array_equal(mat, original)


# LOOKS WRONG: the signature annotates `tol: int`, I would expect `float`, because the documentation says float and an absolute tolerance near zero is not an integer.
# LOOKS WRONG: the signature returns `bool`, but the Returns section says "boolean or array of boolean"; I would expect the two to agree, or the array case to be explained.

# NOT SETTLED: for a stack of matrices such as shape (nfreq, n, n), should the result be one boolean per matrix or a single boolean for the whole stack, and which axes are transposed?
