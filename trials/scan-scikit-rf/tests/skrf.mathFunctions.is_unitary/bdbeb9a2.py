import numpy as np
import pytest

from skrf.mathFunctions import is_unitary


def _check(res, expected):
    # A single 2-D matrix has a single yes/no answer.
    assert np.ndim(res) == 0
    assert np.asarray(res).dtype == np.bool_
    assert bool(res) is expected


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_identity_is_unitary(n):
    # I^H I = I, so the deviation is 0
    _check(is_unitary(np.eye(n, dtype=complex)), True)


def test_integer_permutation_is_unitary():
    # columns are distinct standard basis vectors, so P^T P = I
    mat = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    _check(is_unitary(mat), True)


def test_real_rotation_is_unitary():
    # cos^2 + sin^2 = 1 and -cos*sin + sin*cos = 0
    t = 0.7
    mat = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    _check(is_unitary(mat), True)


def test_diagonal_phases_are_unitary():
    # conj(exp(i a)) * exp(i a) = 1 for each diagonal entry
    mat = np.diag(np.exp(1j * np.array([0.3, -1.2, 2.5])))
    _check(is_unitary(mat), True)


def test_complex_unitary_requires_conjugate_transpose():
    # M^H M = 1/2 [[1+1, i-i], [-i+i, 1+1]] = I
    # (M^T M would be [[0, i], [i, 0]])
    mat = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    _check(is_unitary(mat), True)


def test_dft_matrix_is_unitary():
    # sum_k exp(2*pi*i*k*(a-b)/4) / 4 = 1 if a == b, else 0
    k = np.arange(4)
    mat = np.exp(-2j * np.pi * np.outer(k, k) / 4) / 2
    _check(is_unitary(mat), True)


def test_complex_orthogonal_is_not_unitary():
    # M^T M = I because cosh^2 - sinh^2 = 1, but
    # (M^H M)[0, 0] = cosh(1)^2 + sinh(1)^2 = cosh(2) = 3.76, not 1
    c, s = np.cosh(1.0), np.sinh(1.0)
    mat = np.array([[c, 1j * s], [-1j * s, c]])
    _check(is_unitary(mat), False)


def test_scaled_identity_is_not_unitary():
    # (2I)^H (2I) = 4I, deviation 3
    _check(is_unitary(2 * np.eye(3)), False)


def test_unit_columns_that_are_not_orthogonal():
    # both columns have norm 1, but their inner product is 1*0.6 + 0*0.8 = 0.6
    mat = np.array([[1.0, 0.6], [0.0, 0.8]])
    _check(is_unitary(mat), False)


def test_orthogonal_columns_that_are_not_normalised():
    # M^H M = [[2, 0], [0, 2]], deviation 1
    mat = np.array([[1.0, 1.0], [1.0, -1.0]])
    _check(is_unitary(mat), False)


def test_singular_matrix_is_not_unitary():
    # M^H M = [[2, 2], [2, 2]], not I
    _check(is_unitary(np.ones((2, 2))), False)


@pytest.mark.parametrize("shape", [(3, 2), (2, 3)])
def test_non_square_matrix_is_not_unitary(shape):
    # unitary matrices are square by definition
    _check(is_unitary(np.eye(*shape)), False)


@pytest.mark.parametrize("tol, expected", [(1e-2, True), (1e-4, False)])
def test_tolerance_on_diagonal_error(tol, expected):
    # M = 1.001 I, so M^H M - I = (1.001^2 - 1) I = 0.002001 I
    mat = 1.001 * np.eye(2)
    _check(is_unitary(mat, tol=tol), expected)


@pytest.mark.parametrize("tol, expected", [(1e-2, True), (1e-4, False)])
def test_tolerance_on_off_diagonal_error(tol, expected):
    # M^H M - I = [[0, 0.001], [0.001, 0.000001]], largest entry 0.001
    mat = np.array([[1.0, 0.001], [0.0, 1.0]])
    _check(is_unitary(mat, tol=tol), expected)


def test_default_tolerance_rejects_clear_error():
    # 1.1^2 - 1 = 0.21, which is far from "almost zero"
    _check(is_unitary(1.1 * np.eye(2)), False)


def test_input_is_not_modified():
    # a yes/no test of a matrix should leave the matrix as it was
    mat = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    original = mat.copy()
    is_unitary(mat)
    np.testing.assert_array_equal(mat, original)


# LOOKS WRONG: the signature says the result is `bool`, but the Returns section says "boolean or array of boolean"; I would expect both to describe the same type, including when an array is returned.

# NOT SETTLED: the documentation does not say what a stack of matrices such as shape (nfreq, n, n) gives; should it return one boolean per matrix or a single boolean for the whole stack?
