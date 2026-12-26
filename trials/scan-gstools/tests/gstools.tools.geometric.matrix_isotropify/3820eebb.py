import numpy as np
import pytest

from gstools.tools.geometric import matrix_isotropify

# The documentation does not say whether an anisotropy value is
# transversal/main or main/transversal, so no test fixes a or 1/a.
# The tests assume only that it is a length-scale ratio relative to the main
# axis (axis 0), and that anis[k] belongs to axis k + 1.

CASES = [
    (2, [0.5]),
    (2, [4.0]),
    (3, [0.5, 0.25]),
    (3, [2.0, 5.0]),
    (4, [0.5, 2.0, 8.0]),
]


@pytest.mark.parametrize("dim, anis", CASES)
def test_returns_square_array_of_size_dim(dim, anis):
    result = matrix_isotropify(dim, anis)
    assert isinstance(result, np.ndarray)
    assert result.shape == (dim, dim)  # one row and column per spatial axis


@pytest.mark.parametrize("dim, anis", CASES)
def test_is_pure_stretching_without_mixing_axes(dim, anis):
    result = matrix_isotropify(dim, anis)
    off_diagonal = result[~np.eye(dim, dtype=bool)]
    np.testing.assert_allclose(off_diagonal, 0.0, atol=1e-14)  # stretch only


@pytest.mark.parametrize("dim, anis", CASES)
def test_main_axis_is_not_stretched(dim, anis):
    result = matrix_isotropify(dim, anis)
    assert result[0, 0] == pytest.approx(1.0)  # main / main = 1


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_isotropic_input_gives_identity(dim):
    result = matrix_isotropify(dim, [1.0] * (dim - 1))
    # every ratio is 1, and 1 / 1 = 1, so nothing is stretched
    np.testing.assert_allclose(result, np.eye(dim))


@pytest.mark.parametrize("dim, anis", CASES)
def test_each_transversal_factor_is_ratio_or_its_inverse(dim, anis):
    diagonal = np.diag(matrix_isotropify(dim, anis))
    for factor, ratio in zip(diagonal[1:], anis):
        # factor is ratio or 1 / ratio, depending on the ratio's definition
        assert np.isclose(factor, ratio) or np.isclose(factor, 1.0 / ratio)


def test_same_convention_is_used_on_every_axis():
    diagonal = np.diag(matrix_isotropify(4, [2.0, 4.0, 8.0]))
    as_given = [1.0, 2.0, 4.0, 8.0]
    inverted = [1.0, 0.5, 0.25, 0.125]  # 1/2, 1/4, 1/8
    assert np.allclose(diagonal, as_given) or np.allclose(diagonal, inverted)


def test_inverse_ratios_undo_the_stretching():
    forward = matrix_isotropify(3, [0.5, 4.0])
    backward = matrix_isotropify(3, [2.0, 0.25])  # 1/0.5 = 2, 1/4 = 0.25
    np.testing.assert_allclose(forward @ backward, np.eye(3), atol=1e-14)


# NOT SETTLED: whether `anis` is transversal/main length scale (stretch by 1/anis) or main/transversal (stretch by anis); which definition is meant?
