import numpy as np
import pytest

from gstools.tools.geometric import ang2dir


def _single(angles, **kwargs):
    """Convert one direction, given by its n-1 angles, and flatten the result."""
    return np.ravel(ang2dir([np.array(angles, dtype=np.double)], **kwargs))


@pytest.mark.parametrize(
    "angles",
    [
        [0.3],
        [2.5],
        [-1.2],
        [0.3, 1.1],
        [4.0, 2.2],
        [0.3, 1.1, 2.0],
        [5.1, 0.4, 1.7, 2.9],
    ],
)
def test_n_minus_one_angles_give_n_components(angles):
    result = _single(angles)
    # an n-D direction is described by n-1 angles, so n = len(angles) + 1
    assert result.size == len(angles) + 1


@pytest.mark.parametrize(
    "angles",
    [
        [0.0],
        [0.3],
        [-1.2],
        [0.3, 1.1],
        [4.0, 2.2],
        [0.3, 1.1, 2.0],
        [5.1, 0.4, 1.7, 2.9],
    ],
)
def test_direction_vector_has_unit_length(angles):
    result = _single(angles)
    # spherical angles carry no radius, so a direction has length 1
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_returns_numpy_array():
    result = ang2dir([np.array([0.3])])
    assert isinstance(result, np.ndarray)


def test_2d_component_magnitudes():
    result = _single([0.3])
    # a point on the unit circle at 0.3 rad from a coordinate axis has
    # component magnitudes sin(0.3) = 0.29552 and cos(0.3) = 0.95534
    expected = [np.sin(0.3), np.cos(0.3)]
    np.testing.assert_allclose(np.sort(np.abs(result)), expected)


def test_3d_component_magnitudes_at_45_degrees():
    result = _single([np.pi / 4, np.pi / 4])
    # one component: cos(pi/4) = sqrt(1/2)
    # other two: sin(pi/4) * cos(pi/4) = 1/2 each
    expected = [0.5, 0.5, np.sqrt(0.5)]
    np.testing.assert_allclose(np.sort(np.abs(result)), expected)


@pytest.mark.parametrize("first, second", [(0.2, 1.0), (1.5, -0.7)])
def test_2d_angle_between_directions_is_preserved(first, second):
    dot = np.dot(_single([first]), _single([second]))
    # dot product of unit vectors = cos(angle between them) = cos(first - second)
    assert dot == pytest.approx(np.cos(first - second))


@pytest.mark.parametrize(
    "angles, shifted",
    [
        ([0.3], [0.3 + 2 * np.pi]),
        ([0.3, 1.1], [0.3 + 2 * np.pi, 1.1]),
        ([0.3, 1.1], [0.3, 1.1 + 2 * np.pi]),
    ],
)
def test_full_turn_gives_same_direction(angles, shifted):
    # sin(x + 2 pi) = sin(x) and cos(x + 2 pi) = cos(x)
    np.testing.assert_allclose(_single(shifted), _single(angles), atol=1e-12)


def test_dim_none_matches_dimension_from_angle_count():
    angles = [0.3, 1.1]
    # 2 angles -> dimension 2 + 1 = 3
    np.testing.assert_allclose(
        _single(angles, dim=None), _single(angles, dim=3)
    )


@pytest.mark.parametrize(
    "angles, dim",
    [([0.3, 1.1], 2), ([0.3, 1.1, 2.0], 2), ([0.3, 1.1, 2.0], 3)],
)
def test_dim_cuts_off_higher_dimensions(angles, dim):
    result = _single(angles, dim=dim)
    # information above `dim` is cut, leaving `dim` components
    assert result.size == dim


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_requested_dtype_is_used(dtype):
    result = ang2dir([np.array([0.3, 1.1])], dtype=dtype)
    assert result.dtype == dtype


def test_default_dtype_for_double_input_is_double():
    result = ang2dir([np.array([0.3], dtype=np.double)])
    # np.double by the signature, and also the minimum type holding the input
    assert result.dtype == np.double


# LOOKS WRONG: the docstring says dtype has "Default: None" and is inferred from the input, but the signature has dtype=np.double; I would expect the two to agree, since they give different result types for float32 input.

# NOT SETTLED: the angle convention is not given; in what order are the angles and components, from which axis and in which sense is each angle measured, and is the 3D second angle polar or elevation?
# NOT SETTLED: the layout for several directions is not given; does each list entry (row) hold all angles of one direction or one angle for all directions, and are the output vectors rows or columns?
