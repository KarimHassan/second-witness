import numpy as np
import pytest

from gstools.tools.geometric import matrix_anisometrize

# Reading of the documentation used below:
# the target system has one main axis (the first) and dim - 1 transversal axes.
# "anis" holds the length scales of the transversal axes relative to the main one.
# Making points anisotropic therefore stretches them by S = diag(1, *anis) and
# then turns them into the target system: M = R @ S, with R a proper rotation.
# It follows that M.T @ M = S @ R.T @ R @ S = S**2.


@pytest.mark.parametrize("ratio", [0.25, 1.0, 3.0])
def test_2d_zero_angle_is_pure_stretch(ratio):
    result = matrix_anisometrize(2, 0.0, [ratio])
    # R = identity, so M = diag(1, ratio)
    expected = np.array([[1.0, 0.0], [0.0, ratio]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_3d_zero_angles_is_pure_stretch():
    result = matrix_anisometrize(3, [0.0, 0.0, 0.0], [0.5, 0.2])
    # R = identity, so M = diag(1, 0.5, 0.2)
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.2]])
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_1d_is_identity():
    result = matrix_anisometrize(1, 0.0, [])
    # no transversal axis and no rotation plane: M = [[1]]
    np.testing.assert_allclose(result, np.array([[1.0]]), atol=1e-12)


def test_2d_stretches_points_along_axes():
    matrix = matrix_anisometrize(2, 0.0, [0.5])
    result = matrix @ np.array([2.0, 4.0])
    # (1 * 2, 0.5 * 4) = (2, 2)
    np.testing.assert_allclose(result, [2.0, 2.0], atol=1e-12)


@pytest.mark.parametrize("angle", [0.3, 1.1, -0.7])
def test_2d_rotated_axes_keep_stretched_lengths(angle):
    matrix = matrix_anisometrize(2, angle, [0.25])
    # M.T @ M = diag(1**2, 0.25**2) = diag(1, 0.0625)
    expected = np.array([[1.0, 0.0], [0.0, 0.0625]])
    np.testing.assert_allclose(matrix.T @ matrix, expected, atol=1e-12)


@pytest.mark.parametrize("angle", [0.3, 1.1, -0.7])
def test_2d_determinant_is_anisotropy_ratio(angle):
    matrix = matrix_anisometrize(2, angle, [0.25])
    # det(R) * det(S) = 1 * 0.25
    assert np.linalg.det(matrix) == pytest.approx(0.25)


def test_2d_nonzero_angle_rotates():
    matrix = matrix_anisometrize(2, 0.3, [0.25])
    # the main axis (first column, length 1) must leave the x-axis
    assert abs(matrix[1, 0]) > 1e-4


@pytest.mark.parametrize(
    "angles", [[0.4, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.6], [0.4, 0.5, 0.6]]
)
def test_3d_rotated_axes_keep_stretched_lengths(angles):
    matrix = matrix_anisometrize(3, angles, [0.5, 0.2])
    # M.T @ M = diag(1, 0.5**2, 0.2**2) = diag(1, 0.25, 0.04)
    expected = np.diag([1.0, 0.25, 0.04])
    np.testing.assert_allclose(matrix.T @ matrix, expected, atol=1e-12)


def test_3d_determinant_is_product_of_ratios():
    matrix = matrix_anisometrize(3, [0.4, 0.5, 0.6], [0.5, 0.2])
    # det(R) * det(S) = 1 * 0.5 * 0.2 = 0.1
    assert np.linalg.det(matrix) == pytest.approx(0.1)


def test_2d_float_and_list_angle_agree():
    from_float = matrix_anisometrize(2, 0.3, [0.25])
    from_list = matrix_anisometrize(2, [0.3], [0.25])
    np.testing.assert_allclose(from_float, from_list, atol=1e-12)


# NOT SETTLED: the unit and positive sense of the angles are not stated; are they radians, and does a positive 2D angle turn the target system counterclockwise?
# NOT SETTLED: the meaning of the 3D angle list is not stated; which plane or axis does each angle rotate, in what order, and with what sign?
