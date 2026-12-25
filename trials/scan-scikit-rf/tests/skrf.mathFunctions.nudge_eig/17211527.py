import numpy as np
import pytest

from skrf.constants import EIG_COND, EIG_MIN
from skrf.mathFunctions import nudge_eig


def diag_stack(*diagonals):
    return np.array([np.diag(d) for d in diagonals], dtype=complex)


def check(result, expected):
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)


def test_output_shape_matches_input():
    mat = diag_stack([1, 0, 0.5], [1, 0.5, 0])
    assert nudge_eig(mat, cond=0.1, min_eig=1e-3).shape == (2, 3, 3)


def test_well_conditioned_matrix_is_unchanged():
    # eigenvalues of [[2, 1], [1, 2]] are 3 and 1
    # threshold = max(0.1 * 3, 1e-3) = 0.3, and both exceed it
    mat = np.array([[[2, 1], [1, 2]]], dtype=complex)
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), mat)


def test_zero_eigenvalue_is_set_to_cond_threshold():
    # threshold = max(0.1 * 4, 1e-3) = 0.4
    mat = diag_stack([4, 0])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), diag_stack([4, 0.4]))


def test_min_eig_used_when_larger_than_cond_term():
    # threshold = max(0.01 * 2, 0.5) = 0.5
    mat = diag_stack([2, 0.1])
    check(nudge_eig(mat, cond=0.01, min_eig=0.5), diag_stack([2, 0.5]))


def test_only_eigenvalues_below_threshold_are_changed():
    # threshold = max(0.1 * 10, 1e-3) = 1.0
    # 0.2 < 1.0 becomes 1.0, while 3 and 10 stay
    mat = diag_stack([10, 3, 0.2])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), diag_stack([10, 3, 1.0]))


def test_small_negative_eigenvalue_is_set_to_threshold():
    # |-0.01| < max(0.1 * 1, 1e-3) = 0.1, so it becomes 0.1
    mat = diag_stack([1, -0.01])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), diag_stack([1, 0.1]))


def test_large_negative_eigenvalue_is_unchanged():
    # |-0.5| > max(0.1 * 1, 1e-3) = 0.1
    mat = diag_stack([1, -0.5])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), mat)


def test_small_imaginary_eigenvalue_is_set_to_threshold():
    # |0.01j| = 0.01 < max(0.1 * 1, 1e-3) = 0.1, so it becomes 0.1
    mat = diag_stack([1, 0.01j])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), diag_stack([1, 0.1]))


def test_large_imaginary_eigenvalue_is_unchanged():
    # |0.5j| = 0.5 > max(0.1 * 1, 1e-3) = 0.1
    mat = diag_stack([1, 0.5j])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), mat)


def test_singular_symmetric_matrix_keeps_eigenvectors():
    # eigenvalues 2 and 0; threshold = max(0.1 * 2, 1e-3) = 0.2
    # projector for 0 is [[0.5, -0.5], [-0.5, 0.5]]
    # result = mat + 0.2 * projector = [[1.1, 0.9], [0.9, 1.1]]
    mat = np.array([[[1, 1], [1, 1]]], dtype=float)
    expected = np.array([[[1.1, 0.9], [0.9, 1.1]]])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), expected)


def test_singular_non_symmetric_matrix():
    # eigenvalues 2 and 0; threshold = max(0.1 * 2, 1e-3) = 0.2
    # projector for 0 is I - mat / 2 = [[0, -0.5], [0, 1]]
    # result = mat + 0.2 * projector = [[2, 0.9], [0, 0.2]]
    mat = np.array([[[2, 1], [0, 0]]], dtype=complex)
    expected = np.array([[[2, 0.9], [0, 0.2]]], dtype=complex)
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), expected)


def test_singular_complex_hermitian_matrix():
    # eigenvalues 2 and 0; threshold = max(0.1 * 2, 1e-3) = 0.2
    # result = mat + 0.2 * (I - mat / 2)
    #        = [[1.1, 0.9j], [-0.9j, 1.1]]
    mat = np.array([[[1, 1j], [-1j, 1]]])
    expected = np.array([[[1.1, 0.9j], [-0.9j, 1.1]]])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), expected)


def test_each_matrix_in_stack_is_nudged():
    # both matrices have maximum eigenvalue 5
    # threshold = max(0.1 * 5, 1e-3) = 0.5
    mat = diag_stack([5, 0], [0.1, 5])
    expected = diag_stack([5, 0.5], [0.5, 5])
    check(nudge_eig(mat, cond=0.1, min_eig=1e-3), expected)


@pytest.mark.parametrize("largest", [1.0, 1000.0])
def test_default_cond_and_min_eig_come_from_constants(largest):
    # threshold = max(EIG_COND * largest, EIG_MIN)
    threshold = max(EIG_COND * largest, EIG_MIN)
    mat = diag_stack([largest, 0])
    result = nudge_eig(mat)
    np.testing.assert_allclose(
        result, diag_stack([largest, threshold]), rtol=1e-9, atol=0
    )


# LOOKS WRONG: the threshold is stated as cond * max(eigenvalue), I would expect cond * max(|eigenvalue|), because complex eigenvalues have no ordering and an all-negative spectrum would make the cond term negative.

# NOT SETTLED: whether max(eigenvalue) is taken separately for each matrix or over the whole (nfreqs, nports, nports) stack; which should set the threshold?
