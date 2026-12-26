import numpy as np
import pytest

from gstools.tools.geometric import givens_rotation

CASES = [
    (2, (0, 1)),
    (3, (0, 1)),
    (3, (0, 2)),
    (3, (1, 2)),
    (4, (1, 3)),
    (5, (0, 4)),
    (6, (2, 4)),
]
ANGLES = [-2.5, -0.7, 0.3, 1.0, 2.0, 4.0]


@pytest.mark.parametrize("dim, plane", CASES)
def test_returns_square_real_ndarray(dim, plane):
    result = givens_rotation(dim, list(plane), 0.3)
    assert isinstance(result, np.ndarray)
    assert result.shape == (dim, dim)  # spatial dimension dim -> dim x dim
    assert np.isrealobj(result)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("dim, plane", CASES)
def test_zero_angle_is_identity(dim, plane):
    # rotating by nothing leaves every vector unchanged
    np.testing.assert_allclose(
        givens_rotation(dim, list(plane), 0.0), np.eye(dim), atol=1e-12
    )


@pytest.mark.parametrize("dim, plane", CASES)
@pytest.mark.parametrize("angle", ANGLES)
def test_is_proper_rotation(dim, plane, angle):
    rot = givens_rotation(dim, list(plane), angle)
    # rotation matrix: R^T R = I and det(R) = +1
    np.testing.assert_allclose(rot.T @ rot, np.eye(dim), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)


@pytest.mark.parametrize("dim, plane", CASES)
@pytest.mark.parametrize("angle", ANGLES)
def test_axes_outside_plane_are_unchanged(dim, plane, angle):
    rot = givens_rotation(dim, list(plane), angle)
    for axis in set(range(dim)) - set(plane):
        unit = np.eye(dim)[axis]  # 1 at `axis`, 0 elsewhere
        np.testing.assert_allclose(rot[:, axis], unit, atol=1e-12)
        np.testing.assert_allclose(rot[axis, :], unit, atol=1e-12)


@pytest.mark.parametrize("dim, plane", CASES)
@pytest.mark.parametrize("angle", ANGLES)
def test_plane_block_has_rotation_structure(dim, plane, angle):
    i, j = plane
    rot = givens_rotation(dim, list(plane), angle)
    # a 2D rotation is [[c, -s], [s, c]] up to the sign of s
    assert rot[i, i] == pytest.approx(rot[j, j], abs=1e-12)
    assert rot[i, j] == pytest.approx(-rot[j, i], abs=1e-12)
    # c^2 + s^2 = 1
    assert rot[i, i] ** 2 + rot[j, i] ** 2 == pytest.approx(1.0)


@pytest.mark.parametrize("dim, plane", CASES)
def test_entries_are_cosine_and_sine_of_angle(dim, plane):
    # The unit is not documented, so radians or degrees is accepted,
    # but one unit must explain every angle. The direction is not checked.
    i, j = plane
    angles = [0.3, 1.0, 2.0, 4.0, 30.0]
    matches = []
    for to_radians in (lambda a: a, lambda a: a * np.pi / 180):
        ok = True
        for angle in angles:
            rot = givens_rotation(dim, list(plane), angle)
            cos = np.cos(to_radians(angle))  # diagonal: cos(angle)
            sin = np.abs(np.sin(to_radians(angle)))  # off-diagonal: |sin(angle)|
            actual = [rot[i, i], rot[j, j], abs(rot[i, j]), abs(rot[j, i])]
            ok = ok and np.allclose(actual, [cos, cos, sin, sin], atol=1e-12)
        matches.append(ok)
    assert any(matches)


@pytest.mark.parametrize("dim, plane", CASES)
def test_angles_add_under_composition(dim, plane):
    first = givens_rotation(dim, list(plane), 0.4)
    second = givens_rotation(dim, list(plane), 1.1)
    total = givens_rotation(dim, list(plane), 1.5)  # 0.4 + 1.1 = 1.5
    np.testing.assert_allclose(first @ second, total, atol=1e-12)


@pytest.mark.parametrize("dim, plane", CASES)
def test_negative_angle_is_inverse(dim, plane):
    forward = givens_rotation(dim, list(plane), 0.8)
    backward = givens_rotation(dim, list(plane), -0.8)
    # inverse of a rotation is its transpose
    np.testing.assert_allclose(backward, forward.T, atol=1e-12)


# LOOKS WRONG: `angle` is typed as "float or list", I would expect a single float, because one plane and "the rotation angle" leave no stated meaning for a list.

# NOT SETTLED: The unit of `angle` is not stated; is it in radians or degrees?
# NOT SETTLED: The direction of positive rotation is not stated; does a positive angle turn axis plane[0] towards plane[1], or the reverse, and does swapping the two indices reverse it?
