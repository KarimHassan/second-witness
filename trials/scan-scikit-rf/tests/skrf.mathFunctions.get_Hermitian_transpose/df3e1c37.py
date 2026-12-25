import numpy as np
import pytest

from skrf.mathFunctions import get_Hermitian_transpose


def test_square_complex_matrix():
    mat = np.array([[1 + 2j, 3 + 4j],
                    [5 + 6j, 7 + 8j]])
    # transpose: [[1+2j, 5+6j], [3+4j, 7+8j]]; conjugate flips the imaginary signs
    expected = np.array([[1 - 2j, 5 - 6j],
                         [3 - 4j, 7 - 8j]])
    np.testing.assert_array_equal(get_Hermitian_transpose(mat), expected)


def test_rectangular_complex_matrix():
    mat = np.array([[1 + 1j, 2 - 2j, 3j],
                    [4, -5 + 5j, 6 - 6j]])
    # shape (2, 3) -> (3, 2); element [j, i] = conj(mat[i, j])
    expected = np.array([[1 - 1j, 4],
                         [2 + 2j, -5 - 5j],
                         [-3j, 6 + 6j]])
    result = get_Hermitian_transpose(mat)
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result, expected)


def test_real_matrix_is_plain_transpose():
    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    # conjugation leaves real values unchanged: [[1, 3], [2, 4]]
    expected = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(get_Hermitian_transpose(mat), expected)


def test_hermitian_matrix_is_unchanged():
    mat = np.array([[2, 1 - 3j],
                    [1 + 3j, 5]])
    # conj([0,1]) = 1+3j = [1,0] and the diagonal is real, so the result equals mat
    expected = np.array([[2, 1 - 3j],
                         [1 + 3j, 5]])
    np.testing.assert_array_equal(get_Hermitian_transpose(mat), expected)


def test_applying_twice_returns_original():
    mat = np.array([[1 + 2j, -3j, 4],
                    [5, 6 - 7j, 8 + 9j]])
    # (A^H)^H = A
    result = get_Hermitian_transpose(get_Hermitian_transpose(mat))
    np.testing.assert_array_equal(result, mat)


def test_input_is_not_modified():
    mat = np.array([[1 + 2j, 3 + 4j],
                    [5 + 6j, 7 + 8j]])
    original = mat.copy()
    get_Hermitian_transpose(mat)
    # the documentation describes a returned value, with no in-place change
    np.testing.assert_array_equal(mat, original)


def test_column_vector_becomes_row_vector():
    mat = np.array([[1 + 1j], [2 - 3j]])
    # shape (2, 1) -> (1, 2): [[1-1j, 2+3j]]
    expected = np.array([[1 - 1j, 2 + 3j]])
    result = get_Hermitian_transpose(mat)
    assert result.shape == (1, 2)
    np.testing.assert_array_equal(result, expected)


# NOT SETTLED: the documentation does not say which axes are transposed for arrays with more than two dimensions, such as an (nfreq, n, n) stack; should only the last two axes be swapped, or all axes reversed?
