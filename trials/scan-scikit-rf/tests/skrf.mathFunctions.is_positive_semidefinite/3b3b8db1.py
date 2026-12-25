import numpy as np
import pytest

from skrf.mathFunctions import is_positive_semidefinite


def check(mat, expected, **kwargs):
    result = is_positive_semidefinite(mat, **kwargs)
    assert np.ndim(result) == 0
    assert bool(result) is expected


def hermitian_with_eigenvalues(eigenvalues):
    """Build Q diag(eigenvalues) Q^H with a fixed complex unitary Q."""
    n = len(eigenvalues)
    rng = np.random.default_rng(1234)
    raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, _ = np.linalg.qr(raw)
    mat = q @ np.diag(eigenvalues) @ q.conj().T
    # Remove rounding asymmetry so the input is exactly Hermitian.
    return (mat + mat.conj().T) / 2


def test_identity_is_semidefinite():
    # eigenvalues: 1, 1, 1 -> all nonnegative -> True
    check(np.eye(3), True)


def test_negative_identity_is_not_semidefinite():
    # eigenvalues: -1, -1, -1 -> False
    check(-np.eye(3), False)


def test_zero_eigenvalue_is_allowed():
    # diagonal matrix, eigenvalues: 2, 0 -> all nonnegative -> True
    check(np.diag([2.0, 0.0]), True)


def test_one_negative_eigenvalue_among_positive_ones():
    # diagonal matrix, eigenvalues: 5, 3, -1 -> False
    check(np.diag([5.0, 3.0, -1.0]), False)


def test_negative_off_diagonals_but_semidefinite():
    # [[2,-1],[-1,2]]: eigenvalues 2 - 1 = 1 and 2 + 1 = 3 -> True
    check(np.array([[2.0, -1.0], [-1.0, 2.0]]), True)


def test_positive_entries_but_not_semidefinite():
    # [[1,2],[2,1]]: eigenvalues 1 - 2 = -1 and 1 + 2 = 3 -> False
    check(np.array([[1.0, 2.0], [2.0, 1.0]]), False)


def test_rank_deficient_matrix_with_rounding_error():
    # 3x3 matrix of ones: eigenvalues 3, 0, 0 -> True
    # (computed zeros may be tiny negatives, which the tolerance covers)
    check(np.ones((3, 3)), True)


def test_complex_hermitian_semidefinite():
    # [[2,1j],[-1j,2]]: eigenvalues 2 - 1 = 1 and 2 + 1 = 3 -> True
    check(np.array([[2, 1j], [-1j, 2]]), True)


def test_complex_hermitian_not_semidefinite():
    # [[1,2j],[-2j,1]]: eigenvalues 1 - 2 = -1 and 1 + 2 = 3 -> False
    check(np.array([[1, 2j], [-2j, 1]]), False)


@pytest.mark.parametrize(
    "eigenvalues, expected",
    [
        ([4.0, 2.0, 1.0, 0.5], True),   # smallest is 0.5 >= 0
        ([4.0, 2.0, 1.0, -0.5], False),  # smallest is -0.5 < 0
    ],
)
def test_dense_complex_matrix_with_known_eigenvalues(eigenvalues, expected):
    check(hermitian_with_eigenvalues(eigenvalues), expected)


def test_small_negative_eigenvalue_within_explicit_tolerance():
    # smallest eigenvalue -1e-3; -1e-3 >= -1e-2 -> True
    check(np.diag([1.0, -1e-3]), True, tol=1e-2)


def test_small_negative_eigenvalue_outside_explicit_tolerance():
    # smallest eigenvalue -1e-3; -1e-3 < -1e-4 -> False
    check(np.diag([1.0, -1e-3]), False, tol=1e-4)


def test_input_is_not_modified():
    mat = np.array([[2, 1j], [-1j, 2]])
    original = mat.copy()
    is_positive_semidefinite(mat)
    np.testing.assert_array_equal(mat, original)


# LOOKS WRONG: the return is documented as "bool or array of bool", I would expect it to match the annotation "-> bool" or the parameter to describe stacked matrices, because `mat` is described only as a single matrix.

# NOT SETTLED: non-Hermitian input (e.g. [[1, 5], [0, 1]] has nonnegative eigenvalues but an indefinite quadratic form): should the author return the eigenvalue result, return False, or raise?
