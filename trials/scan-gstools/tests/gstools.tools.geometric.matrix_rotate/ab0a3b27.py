import numpy as np
import pytest

from gstools.tools.geometric import matrix_rotate

# The unit, sense and 3D axis order of the angles are not documented.
# These tests use only properties that hold for any of those choices.

ATOL = 1e-12


def assert_proper_rotation(matrix, dim):
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == (dim, dim)
    # a rotation is orthogonal: R^T R = I
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(dim), atol=ATOL)
    # a rotation excludes reflections: det(R) = +1
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=ATOL)


def test_one_dimension_is_identity():
    # the only proper rotation of a line is [[1]]
    matrix = matrix_rotate(1, 0.0)
    assert_proper_rotation(matrix, 1)
    np.testing.assert_allclose(matrix, [[1.0]], atol=ATOL)


@pytest.mark.parametrize("angle", [-2.5, -0.3, 0.3, 1.0, 4.0])
def test_2d_is_proper_rotation(angle):
    assert_proper_rotation(matrix_rotate(2, angle), 2)


def test_2d_zero_angle_is_identity():
    # no rotation of the target system: R = I
    np.testing.assert_allclose(matrix_rotate(2, 0.0), np.eye(2), atol=ATOL)


def test_2d_nonzero_angle_is_not_identity():
    # 0.3 is not a full turn in radians or degrees
    assert not np.allclose(matrix_rotate(2, 0.3), np.eye(2))


def test_2d_float_and_list_agree():
    # a single angle given as float or list describes the same rotation
    np.testing.assert_allclose(
        matrix_rotate(2, 0.7), matrix_rotate(2, [0.7]), atol=ATOL
    )


def test_2d_angles_add():
    # plane rotations compose by adding angles: R(0.4) R(0.9) = R(0.4 + 0.9)
    np.testing.assert_allclose(
        matrix_rotate(2, 0.4) @ matrix_rotate(2, 0.9),
        matrix_rotate(2, 1.3),
        atol=ATOL,
    )


def test_2d_negative_angle_is_inverse():
    # R(-a) = R(a)^-1 = R(a)^T
    np.testing.assert_allclose(
        matrix_rotate(2, -0.8), matrix_rotate(2, 0.8).T, atol=ATOL
    )


@pytest.mark.parametrize(
    "angles", [[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]]
)
def test_3d_single_angle_keeps_one_axis_fixed(angles):
    matrix = matrix_rotate(3, angles)
    assert_proper_rotation(matrix, 3)
    assert not np.allclose(matrix, np.eye(3))
    # one angle turns one coordinate plane, so one basis vector is unchanged:
    # at least one column equals the matching column of I
    fixed = [np.allclose(matrix[:, i], np.eye(3)[:, i]) for i in range(3)]
    assert sum(fixed) == 1


@pytest.mark.parametrize("position", [0, 1, 2])
def test_3d_negative_single_angle_is_inverse(position):
    angles = np.zeros(3)
    angles[position] = 0.6
    # for a rotation about one axis: R(-a) = R(a)^T
    np.testing.assert_allclose(
        matrix_rotate(3, list(-angles)),
        matrix_rotate(3, list(angles)).T,
        atol=ATOL,
    )


def test_3d_general_angles_are_proper_rotation():
    assert_proper_rotation(matrix_rotate(3, [0.4, -1.1, 2.3]), 3)


def test_3d_zero_angles_are_identity():
    # no rotation about any axis: R = I
    np.testing.assert_allclose(
        matrix_rotate(3, [0.0, 0.0, 0.0]), np.eye(3), atol=ATOL
    )


def test_3d_rotation_preserves_lengths_and_dot_products():
    points = np.array([[1.0, -2.0], [2.0, 0.5], [3.0, 4.0]])
    rotated = matrix_rotate(3, [0.2, 0.5, -0.9]) @ points
    # a rigid rotation keeps the Gram matrix: (R P)^T (R P) = P^T P
    np.testing.assert_allclose(
        rotated.T @ rotated, points.T @ points, atol=1e-10
    )


# NOT SETTLED: the sense and unit of the angles are not stated; does a positive angle turn points counterclockwise (the matrix being R(+angle)) or give their coordinates in axes turned counterclockwise (R(-angle)), and is it in radians?
# NOT SETTLED: the 3D convention is not stated; which axis does each of the three angles turn about, in what order are they applied, and are those axes fixed or moving with the body?
