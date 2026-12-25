import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator


def make_grid():
    # Non-uniform axes with 3 and 4 points, so the two axis lengths differ.
    return (np.array([0.0, 1.0, 4.0]), np.array([-2.0, 0.0, 0.5, 10.0]))


def make_values():
    # Shape (3, 4) = (len(grid[0]), len(grid[1])); every entry is distinct.
    return np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ]
    )


def test_values_returns_ndarray():
    interp = LinearGridInterpolator(make_grid(), make_values())
    assert isinstance(interp.values, np.ndarray)


def test_values_has_grid_shape():
    interp = LinearGridInterpolator(make_grid(), make_values())
    # (len(grid[0]), len(grid[1])) = (3, 4)
    assert interp.values.shape == (3, 4)


def test_values_equal_input():
    interp = LinearGridInterpolator(make_grid(), make_values())
    # "Values on the grid": exactly the supplied array, 1..12 in row-major order.
    expected = np.arange(1.0, 13.0).reshape(3, 4)
    np.testing.assert_array_equal(interp.values, expected)


@pytest.mark.parametrize(
    "i, j, expected",
    [
        (0, 0, 1.0),  # row 0, column 0: 0 * 4 + 0 + 1 = 1
        (0, 3, 4.0),  # row 0, column 3: 0 * 4 + 3 + 1 = 4
        (2, 0, 9.0),  # row 2, column 0: 2 * 4 + 0 + 1 = 9
        (1, 2, 7.0),  # row 1, column 2: 1 * 4 + 2 + 1 = 7
        (2, 3, 12.0),  # row 2, column 3: 2 * 4 + 3 + 1 = 12
    ],
)
def test_values_index_order_follows_grid_axes(i, j, expected):
    interp = LinearGridInterpolator(make_grid(), make_values())
    assert interp.values[i, j] == expected


def test_values_from_nested_lists():
    grid = ([0.0, 1.0], [0.0, 1.0, 2.0])
    interp = LinearGridInterpolator(grid, [[1.5, -2.5, 3.0], [0.0, 4.25, -6.0]])
    assert isinstance(interp.values, np.ndarray)
    # The same numbers as supplied, shape (2, 3).
    np.testing.assert_array_equal(interp.values, np.array([[1.5, -2.5, 3.0], [0.0, 4.25, -6.0]]))


def test_values_from_integer_input_keep_numbers():
    grid = (np.array([0, 1]), np.array([0, 1]))
    interp = LinearGridInterpolator(grid, np.array([[1, 2], [3, 4]]))
    # The same numbers as supplied; the dtype is not specified.
    np.testing.assert_array_equal(interp.values, [[1, 2], [3, 4]])


def test_values_keep_fractional_and_large_magnitudes():
    grid = ([0.0, 1.0], [0.0, 1.0])
    data = np.array([[1e-12, -1e12], [np.pi, 1.0 / 3.0]])
    interp = LinearGridInterpolator(grid, data)
    # Stored grid values are the inputs themselves, so no rounding is expected.
    np.testing.assert_array_equal(interp.values, data)


def test_values_minimum_grid_size():
    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), [[10.0, 20.0], [30.0, 40.0]])
    # Two points per axis gives shape (2, 2).
    assert interp.values.shape == (2, 2)
    np.testing.assert_array_equal(interp.values, [[10.0, 20.0], [30.0, 40.0]])


@pytest.mark.parametrize("fill_value", [np.nan, 0.0, -999.0, None])
def test_values_unaffected_by_fill_value(fill_value):
    interp = LinearGridInterpolator(make_grid(), make_values(), fill_value=fill_value)
    # fill_value applies only to points outside the grid, not to values on it.
    np.testing.assert_array_equal(interp.values, np.arange(1.0, 13.0).reshape(3, 4))


def test_values_differ_for_different_inputs():
    first = LinearGridInterpolator(make_grid(), make_values())
    second = LinearGridInterpolator(make_grid(), make_values() * 2.0)
    # second - first = 2v - v = v
    np.testing.assert_array_equal(second.values - first.values, make_values())


def test_values_stable_across_repeated_access():
    interp = LinearGridInterpolator(make_grid(), make_values())
    before = np.array(interp.values, copy=True)
    np.testing.assert_array_equal(interp.values, before)


# NOT SETTLED: whether `values` is a copy or a view of the caller's array; should later changes to the input or to the returned array affect the interpolator?
