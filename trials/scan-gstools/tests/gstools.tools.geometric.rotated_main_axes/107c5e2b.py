import numpy as np
import pytest

from gstools.tools.geometric import rotated_main_axes

# Generic angles, chosen so that no rotation is trivial in radians or degrees.
CASES = [
    (2, 0.5),
    (2, -1.3),
    (2, [2.1]),
    (3, [0.5, 0.0, 0.0]),
    (3, [0.0, 0.7, 0.0]),
    (3, [0.0, 0.0, 0.9]),
    (3, [0.5, -0.7, 1.1]),
]


@pytest.mark.parametrize("dim, angles", CASES)
def test_returns_real_square_array(dim, angles):
    axes = rotated_main_axes(dim, angles)
    assert isinstance(axes, np.ndarray)
    assert axes.shape == (dim, dim)  # dim axes, each with dim components
    assert np.isrealobj(axes)
    assert np.all(np.isfinite(axes))


@pytest.mark.parametrize("dim, angles", CASES)
def test_axes_are_orthonormal(dim, angles):
    axes = rotated_main_axes(dim, angles)
    # rotations keep lengths and right angles: A A^T = A^T A = I
    np.testing.assert_allclose(axes @ axes.T, np.eye(dim), atol=1e-12)
    np.testing.assert_allclose(axes.T @ axes, np.eye(dim), atol=1e-12)


@pytest.mark.parametrize("dim, angles", CASES)
def test_axes_keep_handedness(dim, angles):
    axes = rotated_main_axes(dim, angles)
    # a rotation has determinant +1; a reflection would give -1
    assert np.linalg.det(axes) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("dim, angles", [(2, 0.0), (3, [0.0, 0.0, 0.0])])
def test_zero_rotation_gives_coordinate_axes(dim, angles):
    # no rotation: the axes are the unit vectors e_i, i.e. the identity
    np.testing.assert_allclose(
        rotated_main_axes(dim, angles), np.eye(dim), atol=1e-12
    )


@pytest.mark.parametrize("dim, angles", CASES)
def test_nonzero_rotation_changes_axes(dim, angles):
    axes = rotated_main_axes(dim, angles)
    # a nontrivial rotation cannot leave all axes at the identity
    assert not np.allclose(axes, np.eye(dim))


def test_2d_float_and_list_angle_agree():
    # the angle may be given as a float or as a list
    np.testing.assert_allclose(
        rotated_main_axes(2, 0.5), rotated_main_axes(2, [0.5]), atol=1e-12
    )


def test_2d_second_axis_is_perpendicular_with_fixed_orientation():
    axes = rotated_main_axes(2, 0.5)
    a, b = axes[0]
    # proper 2D rotation [[a, b], [c, d]] requires c = -b and d = a
    np.testing.assert_allclose(axes[1], [-b, a], atol=1e-12)


def test_2d_opposite_angle_gives_inverse_rotation():
    # R(-t) = R(t)^-1, so R(t) R(-t) = I
    product = rotated_main_axes(2, 0.8) @ rotated_main_axes(2, -0.8)
    np.testing.assert_allclose(product, np.eye(2), atol=1e-12)


def test_2d_rotations_add():
    # planar rotations compose by adding angles: R(0.3) R(0.4) = R(0.7)
    product = rotated_main_axes(2, 0.3) @ rotated_main_axes(2, 0.4)
    np.testing.assert_allclose(product, rotated_main_axes(2, 0.7), atol=1e-12)


# NOT SETTLED: angle convention, are angles in radians or degrees, which sense is positive, and in 3D which planes do they rotate and in what order?
# NOT SETTLED: array layout, is each main axis a row or a column of the returned array?
