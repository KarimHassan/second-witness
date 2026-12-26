import numpy as np
import pytest

from gstools.tools.geometric import matrix_isometrize

# Angles and anisotropy ratios used below are arbitrary non-special values.
CASES = [
    (2, [0.3], [2.0]),
    (2, [-1.1], [0.25]),
    (3, [0.3, 0.7, -0.4], [2.0, 5.0]),
    (3, [1.2, -0.2, 0.9], [0.5, 0.1]),
]


@pytest.mark.parametrize("dim, angles, anis", CASES)
def test_returns_real_square_array(dim, angles, anis):
    mat = matrix_isometrize(dim, angles, anis)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (dim, dim)  # maps dim coordinates to dim coordinates
    assert np.isrealobj(mat)
    assert np.all(np.isfinite(mat))


@pytest.mark.parametrize("dim, angles", [(2, [0.0]), (3, [0.0, 0.0, 0.0])])
def test_no_rotation_and_isotropic_is_identity(dim, angles):
    mat = matrix_isometrize(dim, angles, [1.0] * (dim - 1))
    # nothing to derotate and nothing to rescale: I * x = x
    np.testing.assert_allclose(mat, np.eye(dim), atol=1e-12)


@pytest.mark.parametrize(
    "dim, angles",
    [(2, [0.3]), (2, [-2.0]), (3, [0.3, 0.7, -0.4]), (3, [1.2, -0.2, 0.9])],
)
def test_isotropic_case_is_proper_rotation(dim, angles):
    mat = matrix_isometrize(dim, angles, [1.0] * (dim - 1))
    # a pure derotation satisfies R^T R = I and det(R) = +1
    np.testing.assert_allclose(mat.T @ mat, np.eye(dim), atol=1e-12)
    assert np.linalg.det(mat) == pytest.approx(1.0)


def test_nonzero_angle_actually_rotates():
    mat = matrix_isometrize(2, [0.3], [1.0])
    # 0.3 is not a full turn in radians or degrees, so R != I
    assert not np.allclose(mat, np.eye(2), atol=1e-6)


@pytest.mark.parametrize("dim, anis", [(2, [4.0]), (3, [2.0, 5.0])])
def test_unrotated_anisotropy_is_pure_axis_scaling(dim, anis):
    angles = [0.0] if dim == 2 else [0.0, 0.0, 0.0]
    mat = matrix_isometrize(dim, angles, anis)
    diag = np.diag(mat)
    np.testing.assert_allclose(mat, np.diag(diag), atol=1e-12)
    # The main direction keeps factor 1. Transversal factors are the ratios
    # or their reciprocals (the direction of the ratio is not documented):
    # dim 2: [1, 4] or [1/4, 1] = [0.25, 1]
    # dim 3: [1, 2, 5] or [1/5, 1/2, 1] = [0.2, 0.5, 1]
    direct = np.sort([1.0] + anis)
    inverse = np.sort([1.0] + [1.0 / a for a in anis])
    assert np.allclose(np.sort(diag), direct) or np.allclose(
        np.sort(diag), inverse
    )


@pytest.mark.parametrize("dim, angles, anis", CASES)
def test_derotates_first_then_rescales(dim, angles, anis):
    zero = [0.0] * len(angles)
    full = matrix_isometrize(dim, angles, anis)
    rotation = matrix_isometrize(dim, angles, [1.0] * (dim - 1))
    scaling = matrix_isometrize(dim, zero, anis)
    # anisotropy belongs to the target system's axes, so
    # M x = S (R x): derotate with R, then rescale with S
    np.testing.assert_allclose(full, scaling @ rotation, atol=1e-12)


@pytest.mark.parametrize("dim, angles, anis", CASES)
def test_volume_factor(dim, angles, anis):
    det = np.linalg.det(matrix_isometrize(dim, angles, anis))
    # det(S R) = det(S) * 1 = product of the ratios, or its reciprocal
    prod = np.prod(anis)
    assert det == pytest.approx(prod) or det == pytest.approx(1.0 / prod)


def test_2d_opposite_angles_are_inverse():
    plus = matrix_isometrize(2, [0.3], [1.0])
    minus = matrix_isometrize(2, [-0.3], [1.0])
    # R(0.3) R(-0.3) = R(0) = I
    np.testing.assert_allclose(plus @ minus, np.eye(2), atol=1e-12)


def test_2d_rotation_angles_add():
    first = matrix_isometrize(2, [0.3], [1.0])
    second = matrix_isometrize(2, [0.5], [1.0])
    total = matrix_isometrize(2, [0.8], [1.0])
    # R(0.3) R(0.5) = R(0.3 + 0.5) = R(0.8)
    np.testing.assert_allclose(first @ second, total, atol=1e-12)


def test_2d_scalar_angle_equals_list_angle():
    from_float = matrix_isometrize(2, 0.3, [2.0])
    from_list = matrix_isometrize(2, [0.3], [2.0])
    # the documentation allows a float or a list for the same angle
    np.testing.assert_allclose(from_float, from_list, atol=1e-12)


# NOT SETTLED: `anis` does not say which length scale is divided by which; is it transversal/main (points divided by anis) or main/transversal (points multiplied by anis)?
# NOT SETTLED: `angles` has no unit, positive sense or 3D axis order; are they radians, counterclockwise, and applied in which sequence about which axes?
