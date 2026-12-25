import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator


def make_grid(nx, ny):
    return (np.arange(nx, dtype=float), np.arange(ny, dtype=float))


def test_values_returns_supplied_values():
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    interp = LinearGridInterpolator(make_grid(2, 3), values)
    # values on the grid are the input itself
    expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(interp.values, expected)


def test_values_is_numpy_array_for_nested_list_input():
    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), [[1.5, -2.5], [3.5, 4.5]])
    assert isinstance(interp.values, np.ndarray)
    # same numbers, same positions as the nested list
    np.testing.assert_array_equal(interp.values, np.array([[1.5, -2.5], [3.5, 4.5]]))


@pytest.mark.parametrize("nx, ny", [(2, 2), (2, 5), (5, 2), (4, 3)])
def test_values_shape_matches_grid_lengths(nx, ny):
    values = np.arange(nx * ny, dtype=float).reshape(nx, ny)
    interp = LinearGridInterpolator(make_grid(nx, ny), values)
    # documented shape: (len(grid[0]), len(grid[1]))
    assert interp.values.shape == (nx, ny)


def test_values_first_axis_follows_first_grid_axis():
    x = np.array([0.0, 10.0, 30.0])
    y = np.array([1.0, 2.0])
    # v[i, j] = x[i] + 100 * y[j]
    values = x[:, None] + 100.0 * y[None, :]
    interp = LinearGridInterpolator((x, y), values)
    # x=0: 0+100, 0+200; x=10: 10+100, 10+200; x=30: 30+100, 30+200
    expected = np.array([[100.0, 200.0], [110.0, 210.0], [130.0, 230.0]])
    np.testing.assert_array_equal(interp.values, expected)


def test_values_accepts_integer_input_without_changing_numbers():
    interp = LinearGridInterpolator(make_grid(2, 2), np.array([[1, 2], [3, 4]]))
    # integers 1..4 are exactly representable, whatever the dtype
    np.testing.assert_array_equal(interp.values, np.array([[1, 2], [3, 4]]))


def test_values_preserves_nan_entries():
    values = np.array([[np.nan, 1.0], [2.0, 3.0]])
    interp = LinearGridInterpolator(make_grid(2, 2), values)
    # the NaN stays at [0, 0]; the other entries are unchanged
    np.testing.assert_array_equal(interp.values, np.array([[np.nan, 1.0], [2.0, 3.0]]))


@pytest.mark.parametrize("fill_value", [np.nan, -999.0, None])
def test_values_is_independent_of_fill_value(fill_value):
    values = np.array([[0.5, 1.5], [2.5, 3.5]])
    interp = LinearGridInterpolator(make_grid(2, 2), values, fill_value=fill_value)
    # fill_value only applies to points outside the grid, not to stored values
    np.testing.assert_array_equal(interp.values, np.array([[0.5, 1.5], [2.5, 3.5]]))


def test_values_is_stable_across_repeated_access():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    interp = LinearGridInterpolator(make_grid(2, 2), values)
    first = np.array(interp.values, copy=True)
    # reading the property has no documented side effect, so both reads agree
    np.testing.assert_array_equal(interp.values, first)


# NOT SETTLED: the `values` property may return a copy, a read-only view or the live array (possibly shared with the caller's input); should mutating either one change the interpolator?
