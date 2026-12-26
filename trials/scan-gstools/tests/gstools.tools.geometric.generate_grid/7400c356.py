import itertools

import numpy as np
import pytest

from gstools.tools.geometric import generate_grid


def _sort_points(points):
    """Sort the columns (points) of a (dim, n) array lexicographically."""
    points = np.asarray(points)
    # np.lexsort treats the last key as primary, so reverse the rows
    return points[:, np.lexsort(points[::-1])]


def _assert_same_points(result, expected):
    """Compare two sets of points without assuming an ordering."""
    result = np.asarray(result)
    expected = np.asarray(expected)
    assert result.shape == expected.shape
    np.testing.assert_allclose(_sort_points(result), _sort_points(expected))


def test_returns_ndarray():
    result = generate_grid((np.array([0.0, 1.0]), np.array([2.0, 3.0])))
    assert isinstance(result, np.ndarray)


def test_one_dimension():
    result = generate_grid((np.array([1.0, 2.5, 7.0]),))
    # 1 axis, 3 values: shape (1, 3)
    expected = np.array([[1.0, 2.5, 7.0]])
    _assert_same_points(result, expected)


def test_two_dimensions():
    x = np.array([0.0, 1.0])
    y = np.array([10.0, 20.0, 30.0])
    result = generate_grid((x, y))
    # 2 axes, 2 * 3 = 6 points: every x paired with every y
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [10.0, 20.0, 30.0, 10.0, 20.0, 30.0],
        ]
    )
    _assert_same_points(result, expected)


def test_three_dimensions():
    x = np.array([1.0, 2.0])
    y = np.array([3.0, 4.0])
    z = np.array([5.0, 6.0])
    result = generate_grid((x, y, z))
    # 3 axes, 2 * 2 * 2 = 8 points
    expected = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
            [3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0],
            [5.0, 6.0, 5.0, 6.0, 5.0, 6.0, 5.0, 6.0],
        ]
    )
    _assert_same_points(result, expected)


@pytest.mark.parametrize(
    "axes",
    [
        # 4 * 2 = 8 points
        ([-3.0, -1.0, 0.5, 9.0], [100.0, -100.0]),
        # 2 * 5 * 3 = 30 points
        ([0.1, 0.2], [5.0, 4.0, 3.0, 2.0, 1.0], [-1.0, 0.0, 1.0]),
        # 2 * 3 * 2 * 4 = 48 points
        ([0.0, 1.0], [2.0, 3.0, 4.0], [5.0, 6.0], [7.0, 8.0, 9.0, 10.0]),
    ],
)
def test_grid_is_cartesian_product(axes):
    pos = tuple(np.array(axis) for axis in axes)
    result = generate_grid(pos)
    # shape is (number of axes, product of axis lengths)
    expected = np.array(list(itertools.product(*axes))).T
    _assert_same_points(result, expected)


def test_axis_with_single_value():
    result = generate_grid((np.array([4.0]), np.array([1.0, 2.0, 3.0])))
    # 1 * 3 = 3 points, all with first coordinate 4
    expected = np.array([[4.0, 4.0, 4.0], [1.0, 2.0, 3.0]])
    _assert_same_points(result, expected)


def test_integer_axes():
    result = generate_grid((np.array([1, 2]), np.array([3, 4])))
    # 2 * 2 = 4 points
    expected = np.array([[1, 1, 2, 2], [3, 4, 3, 4]])
    _assert_same_points(result, expected)


# NOT SETTLED: the order of the points in the returned array is not stated; should the first axis vary slowest (matrix "ij" indexing) or fastest?
