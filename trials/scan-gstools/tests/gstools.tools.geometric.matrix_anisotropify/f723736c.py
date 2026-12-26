import numpy as np
import pytest

from gstools.tools.geometric import matrix_anisotropify

# The documentation does not say whether a transversal diagonal entry is the
# anisotropy value or its reciprocal. These tests accept either, but require
# the same choice for every entry, dimension and input.

CASES = [
    (2, [0.5]),
    (2, [4.0]),
    (3, [0.5, 0.25]),
    (3, [2.0, 5.0]),
    (3, [0.2, 3.0]),
    (4, [0.5, 2.0, 8.0]),
]


@pytest.mark.parametrize("dim, anis", CASES)
def test_returns_square_array_of_spatial_dimension(dim, anis):
    result = matrix_anisotropify(dim, anis)
    assert isinstance(result, np.ndarray)
    assert result.shape == (dim, dim)  # one row and column per spatial axis


@pytest.mark.parametrize("dim, anis", CASES)
def test_pure_stretching_matrix_is_diagonal(dim, anis):
    result = matrix_anisotropify(dim, anis)
    off_diagonal = result[~np.eye(dim, dtype=bool)]
    np.testing.assert_allclose(off_diagonal, 0.0, atol=1e-14)  # no mixing of axes


@pytest.mark.parametrize("dim, anis", CASES)
def test_main_direction_is_not_stretched(dim, anis):
    result = matrix_anisotropify(dim, anis)
    assert result[0, 0] == pytest.approx(1.0)  # main axis relative to itself = 1


@pytest.mark.parametrize("dim, anis", CASES)
def test_transversal_entries_follow_anisotropy_in_order(dim, anis):
    diagonal = np.diag(matrix_anisotropify(dim, anis))[1:]
    direct = np.array(anis)  # entry i + 1 = anis[i]
    reciprocal = 1.0 / np.array(anis)  # entry i + 1 = 1 / anis[i]
    assert np.allclose(diagonal, direct) or np.allclose(diagonal, reciprocal)


def test_same_convention_is_used_for_all_inputs():
    # anis = 2 gives either 2 or 1/2; anis = 5 must then give 5 or 1/5 to match
    first = matrix_anisotropify(2, [2.0])[1, 1]
    second = matrix_anisotropify(3, [5.0, 5.0])[1, 1]
    direct = np.isclose(first, 2.0) and np.isclose(second, 5.0)
    reciprocal = np.isclose(first, 0.5) and np.isclose(second, 0.2)  # 1/2, 1/5
    assert direct or reciprocal


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_isotropic_input_gives_identity(dim):
    result = matrix_anisotropify(dim, [1.0] * (dim - 1))
    np.testing.assert_allclose(result, np.eye(dim))  # all ratios 1: no stretching


def test_reciprocal_anisotropy_gives_inverse_matrix():
    forward = matrix_anisotropify(3, [0.5, 4.0])
    backward = matrix_anisotropify(3, [2.0, 0.25])  # 1/0.5 = 2, 1/4 = 0.25
    np.testing.assert_allclose(forward @ backward, np.eye(3), atol=1e-14)


def test_successive_stretches_multiply():
    first = matrix_anisotropify(3, [2.0, 3.0])
    second = matrix_anisotropify(3, [5.0, 0.5])
    combined = matrix_anisotropify(3, [10.0, 1.5])  # 2*5 = 10, 3*0.5 = 1.5
    np.testing.assert_allclose(first @ second, combined)


def test_input_list_is_not_modified():
    anis = [0.5, 0.25]
    matrix_anisotropify(3, anis)
    assert anis == [0.5, 0.25]


# NOT SETTLED: Is each transversal diagonal entry anis[i] or 1/anis[i]? Please state the definition of anis (e.g. transversal over main length scale) and whether the matrix maps isotropic to anisotropic coordinates or the reverse.
