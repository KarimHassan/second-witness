import numpy as np
import pytest

from gstools.tools.geometric import generate_st_grid


def _sort_columns(points):
    """Sort the points (columns), as their order is not documented."""
    points = np.asarray(points, dtype=float)
    return points[:, np.lexsort(points[::-1])]


def _assert_same_points(result, expected):
    expected = np.asarray(expected, dtype=float)
    assert isinstance(result, np.ndarray)
    assert result.shape == expected.shape
    np.testing.assert_allclose(_sort_columns(result), _sort_columns(expected))


def test_unstructured_1d():
    pos = (np.array([1.0, 2.0, 3.0]),)
    time = np.array([10.0, 20.0])
    result = generate_st_grid(pos, time, mesh_type="unstructured")
    # 1 space dim + time = 2 rows; 3 points * 2 times = 6 columns
    expected = [
        [1, 2, 3, 1, 2, 3],  # each x once per time
        [10, 10, 10, 20, 20, 20],  # each time once per x
    ]
    _assert_same_points(result, expected)


def test_unstructured_2d_keeps_coordinates_paired():
    pos = (np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
    time = np.array([10.0, 20.0])
    result = generate_st_grid(pos, time, mesh_type="unstructured")
    # 2 + 1 = 3 rows; 3 points * 2 times = 6 columns
    expected = [
        [1, 2, 3, 1, 2, 3],  # x of the points (1,4), (2,5), (3,6)
        [4, 5, 6, 4, 5, 6],  # y stays paired with its x
        [10, 10, 10, 20, 20, 20],  # time is the last row
    ]
    _assert_same_points(result, expected)


def test_unstructured_3d():
    pos = (
        np.array([1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([5.0, 6.0]),
    )
    time = np.array([7.0, 8.0, 9.0])
    result = generate_st_grid(pos, time, mesh_type="unstructured")
    # 3 + 1 = 4 rows; 2 points * 3 times = 6 columns
    expected = [
        [1, 2, 1, 2, 1, 2],  # x
        [3, 4, 3, 4, 3, 4],  # y
        [5, 6, 5, 6, 5, 6],  # z
        [7, 7, 8, 8, 9, 9],  # t
    ]
    _assert_same_points(result, expected)


def test_default_mesh_type_is_unstructured():
    pos = (np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    time = np.array([5.0, 6.0])
    result = generate_st_grid(pos, time)
    # 2 paired points * 2 times = 4 columns (structured would give 2*2*2 = 8)
    expected = [
        [1, 2, 1, 2],  # x
        [3, 4, 3, 4],  # y
        [5, 5, 6, 6],  # t
    ]
    _assert_same_points(result, expected)


def test_structured_1d():
    pos = (np.array([1.0, 2.0, 3.0]),)
    time = np.array([10.0, 20.0])
    result = generate_st_grid(pos, time, mesh_type="structured")
    # 1 + 1 = 2 rows; 3 x-values * 2 times = 6 columns
    expected = [
        [1, 1, 2, 2, 3, 3],  # x
        [10, 20, 10, 20, 10, 20],  # t
    ]
    _assert_same_points(result, expected)


def test_structured_2d():
    pos = (np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0]))
    time = np.array([10.0, 20.0])
    result = generate_st_grid(pos, time, mesh_type="structured")
    # 2 + 1 = 3 rows; 2 x-values * 3 y-values * 2 times = 12 columns
    expected = [
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],  # x
        [3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5],  # y
        [10, 20, 10, 20, 10, 20, 10, 20, 10, 20, 10, 20],  # t
    ]
    _assert_same_points(result, expected)


def test_structured_3d():
    pos = (
        np.array([1.0, 2.0]),
        np.array([3.0, 4.0]),
        np.array([5.0, 6.0]),
    )
    time = np.array([7.0, 8.0])
    result = generate_st_grid(pos, time, mesh_type="structured")
    # 3 + 1 = 4 rows; 2 * 2 * 2 * 2 = 16 columns
    expected = [
        [1] * 8 + [2] * 8,  # x
        ([3] * 4 + [4] * 4) * 2,  # y
        ([5] * 2 + [6] * 2) * 4,  # z
        [7, 8] * 8,  # t
    ]
    _assert_same_points(result, expected)


@pytest.mark.parametrize("time", [[0, 1, 2], (0, 1, 2), range(3)])
def test_time_accepts_iterables(time):
    pos = (np.array([4.0, 5.0]),)
    result = generate_st_grid(pos, time)
    # 2 points * 3 times = 6 columns
    expected = [
        [4, 5, 4, 5, 4, 5],  # x
        [0, 0, 1, 1, 2, 2],  # t
    ]
    _assert_same_points(result, expected)


# NOT SETTLED: the order of the points in the output is not stated; should space or time vary fastest (all positions per time step, or all times per position)?
