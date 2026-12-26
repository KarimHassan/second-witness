import numpy as np
import pytest

from gstools.tools.geometric import matrix_derotate

# Angle sets use 1 angle in 2D and 3 angles in 3D (the number of rotation planes).
CASES = [
    (2, 0.3),
    (2, [-1.2]),
    (3, [0.3, 0.0, 0.0]),
    (3, [0.0, -0.7, 0.0]),
    (3, [0.0, 0.0, 1.1]),
    (3, [0.3, -0.7, 1.1]),
]

SINGLE_PLANE_3D = [
    [0.4, 0.0, 0.0],
    [0.0, 0.4, 0.0],
    [0.0, 0.0, 0.4],
]


@pytest.mark.parametrize("dim, angles", CASES)
def test_returns_square_array_of_spatial_dimension(dim, angles):
    result = matrix_derotate(dim, angles)
    assert isinstance(result, np.ndarray)
    # a matrix acting on dim-dimensional points has shape (dim, dim)
    assert result.shape == (dim, dim)


@pytest.mark.parametrize("dim, angles", CASES)
def test_matrix_is_orthogonal(dim, angles):
    result = matrix_derotate(dim, angles)
    # a rotation preserves lengths and angles, so M^T M = I
    np.testing.assert_allclose(result.T @ result, np.eye(dim), atol=1e-12)


@pytest.mark.parametrize("dim, angles", CASES)
def test_matrix_has_unit_determinant(dim, angles):
    result = matrix_derotate(dim, angles)
    # a proper rotation (no reflection) has det = +1
    assert np.linalg.det(result) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("dim, angles", [(2, 0.0), (3, [0.0, 0.0, 0.0])])
def test_zero_angles_give_identity(dim, angles):
    # no rotation to undo: every point stays where it is
    np.testing.assert_allclose(
        matrix_derotate(dim, angles), np.eye(dim), atol=1e-12
    )


def test_one_dimension_is_identity():
    # 1D has no rotation planes, so the only proper rotation is [[1]]
    np.testing.assert_allclose(matrix_derotate(1, []), [[1.0]], atol=1e-12)


def test_2d_float_and_list_are_equivalent():
    np.testing.assert_allclose(
        matrix_derotate(2, 0.3), matrix_derotate(2, [0.3]), atol=1e-12
    )


def test_2d_nonzero_angle_changes_points():
    # 0.3 is not a full turn in radians or degrees, so M != I
    assert not np.allclose(matrix_derotate(2, 0.3), np.eye(2))


def test_2d_opposite_angle_is_inverse():
    # M(-a) = M(a)^-1 = M(a)^T
    np.testing.assert_allclose(
        matrix_derotate(2, -0.3), matrix_derotate(2, 0.3).T, atol=1e-12
    )


def test_2d_angles_add():
    # rotations in one plane compose by adding angles: 0.3 + 0.5 = 0.8
    np.testing.assert_allclose(
        matrix_derotate(2, 0.3) @ matrix_derotate(2, 0.5),
        matrix_derotate(2, 0.8),
        atol=1e-12,
    )


@pytest.mark.parametrize("angles", SINGLE_PLANE_3D)
def test_3d_single_opposite_angle_is_inverse(angles):
    negated = [-a for a in angles]
    # with one nonzero angle, M(-a) = M(a)^T
    np.testing.assert_allclose(
        matrix_derotate(3, negated),
        matrix_derotate(3, angles).T,
        atol=1e-12,
    )


@pytest.mark.parametrize("angles", SINGLE_PLANE_3D)
def test_3d_single_angles_add(angles):
    doubled = [2 * a for a in angles]
    single = matrix_derotate(3, angles)
    # same plane twice: 0.4 + 0.4 = 0.8
    np.testing.assert_allclose(
        single @ single, matrix_derotate(3, doubled), atol=1e-12
    )


# NOT SETTLED: the angle unit and positive direction are not stated; are angles in radians, measured counterclockwise for the target system, with the matrix applied as M @ point?
# NOT SETTLED: the 3D angle convention is not stated; which plane or axis does each angle rotate, and in what order are the rotations composed?
