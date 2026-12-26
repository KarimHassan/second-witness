import numpy as np
import pytest

from gstools.tools.geometric import no_of_angles


def test_one_dimension_has_no_rotation():
    # A line has no coordinate plane to rotate in: 1 * 0 / 2 = 0
    assert no_of_angles(1) == 0


def test_two_dimensions_has_one_angle():
    # Only the x-y plane: 2 * 1 / 2 = 1
    assert no_of_angles(2) == 1


def test_three_dimensions_has_three_angles():
    # Planes x-y, x-z, y-z: 3 * 2 / 2 = 3
    assert no_of_angles(3) == 3


@pytest.mark.parametrize(
    "dim, expected",
    [
        (4, 6),  # 4 * 3 / 2 = 6
        (5, 10),  # 5 * 4 / 2 = 10
        (6, 15),  # 6 * 5 / 2 = 15
        (10, 45),  # 10 * 9 / 2 = 45
    ],
)
def test_higher_dimensions_have_one_angle_per_coordinate_plane(dim, expected):
    # A general rotation in dim dimensions has dim * (dim - 1) / 2 parameters
    assert no_of_angles(dim) == expected


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_returns_integer(dim):
    # The documented return type is int
    result = no_of_angles(dim)
    assert isinstance(result, (int, np.integer))
    assert not isinstance(result, bool)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 7])
def test_adding_a_dimension_adds_one_plane_per_existing_axis(dim):
    # The new axis forms one new plane with each of the dim existing axes:
    # (dim + 1) * dim / 2 - dim * (dim - 1) / 2 = dim
    assert no_of_angles(dim + 1) - no_of_angles(dim) == dim
