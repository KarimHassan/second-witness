import numpy as np
import pytest

from gstools.tools.geometric import rotation_planes


def _plane_count(dim):
    # number of unordered pairs of distinct axes
    return dim * (dim - 1) // 2


def _axis_labels(planes):
    return sorted({axis for plane in planes for axis in plane})


@pytest.mark.parametrize(
    "dim, expected",
    [
        (1, 0),  # 1 * 0 / 2 = 0
        (2, 1),  # 2 * 1 / 2 = 1
        (3, 3),  # 3 * 2 / 2 = 3
        (4, 6),  # 4 * 3 / 2 = 6
        (5, 10),  # 5 * 4 / 2 = 10
        (10, 45),  # 10 * 9 / 2 = 45
    ],
)
def test_number_of_planes(dim, expected):
    assert len(rotation_planes(dim)) == expected


def test_one_dimension_has_no_planes():
    # a line contains no 2D sub-plane: 1 * 0 / 2 = 0
    assert rotation_planes(1) == []


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 7])
def test_returns_list_of_integer_pairs(dim):
    planes = rotation_planes(dim)
    assert isinstance(planes, list)
    for plane in planes:
        assert isinstance(plane, tuple)
        assert len(plane) == 2  # a 2D plane is spanned by 2 axes
        assert all(isinstance(axis, (int, np.integer)) for axis in plane)


@pytest.mark.parametrize("dim", [2, 3, 4, 7])
def test_each_plane_uses_two_distinct_axes(dim):
    for first, second in rotation_planes(dim):
        assert first != second


@pytest.mark.parametrize("dim", [2, 3, 4, 7])
def test_no_plane_is_repeated(dim):
    # (a, b) and (b, a) span the same plane
    planes = rotation_planes(dim)
    unique = {frozenset(plane) for plane in planes}
    assert len(unique) == len(planes)


@pytest.mark.parametrize("dim", [2, 3, 4, 7])
def test_axes_cover_the_whole_space(dim):
    labels = _axis_labels(rotation_planes(dim))
    # dim axes, numbered consecutively from either 0 or 1
    assert len(labels) == dim
    assert labels[0] in (0, 1)
    assert labels == list(range(labels[0], labels[0] + dim))


@pytest.mark.parametrize("dim", [2, 3, 4, 7])
def test_every_pair_of_axes_is_present(dim):
    planes = rotation_planes(dim)
    labels = _axis_labels(planes)
    expected = {
        frozenset((a, b)) for a in labels for b in labels if a != b
    }
    assert {frozenset(plane) for plane in planes} == expected


# NOT SETTLED: the order of the planes and of the two axes inside each tuple (which sets the rotation sense) is unstated; which ordering and orientation should callers rely on when matching rotation angles to planes?
# NOT SETTLED: the axis numbering base is unstated; are the returned integers 0-based array axes or 1-based dimension numbers?
