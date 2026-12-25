import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator


def test_values_returns_ndarray_from_nested_lists():
    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), [[1.0, 2.0], [3.0, 4.0]])

    result = interp.values

    assert isinstance(result, np.ndarray)
    # Input rows are [1, 2] and [3, 4], so the values on the grid are the same.
    np.testing.assert_array_equal(result, np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_values_shape_follows_grid_axis_order():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    values = np.arange(12.0).reshape(3, 4)

    result = LinearGridInterpolator((x, y), values).values

    # (len(x), len(y)) = (3, 4)
    assert result.shape == (3, 4)
    # arange(12) in 3 rows of 4: [0..3], [4..7], [8..11]
    np.testing.assert_array_equal(
        result,
        np.array([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]]),
    )


def test_values_indexed_by_first_then_second_axis():
    x = np.array([0.0, 1.0, 5.0])
    y = np.array([-2.0, 3.0])
    values = np.array([[100.0 * xi + yj for yj in y] for xi in x])

    result = LinearGridInterpolator((x, y), values).values

    assert result[0, 0] == -2.0  # 100*0 + (-2)
    assert result[0, 1] == 3.0  # 100*0 + 3
    assert result[1, 0] == 98.0  # 100*1 + (-2)
    assert result[2, 1] == 503.0  # 100*5 + 3


def test_values_with_integer_input_keeps_numbers():
    interp = LinearGridInterpolator(([0, 1], [0, 1, 2]), [[1, 2, 3], [4, 5, 6]])

    # Same numbers as the input; the dtype is not specified by the documentation.
    np.testing.assert_array_equal(interp.values, [[1, 2, 3], [4, 5, 6]])


def test_values_preserves_negative_and_fractional_numbers():
    values = np.array([[-1.5, 0.0], [2.25, -1000.125]])

    result = LinearGridInterpolator(([0.0, 0.1], [5.0, 500.0]), values).values

    # Values on the grid are the supplied ones, with no scaling or offset.
    np.testing.assert_array_equal(result, [[-1.5, 0.0], [2.25, -1000.125]])


@pytest.mark.parametrize("fill_value", [np.nan, 0.0, -99.0, None])
def test_values_unaffected_by_fill_value(fill_value):
    values = np.array([[1.0, 2.0], [3.0, 4.0]])

    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), values, fill_value=fill_value)

    # fill_value applies only to points outside the grid, so grid values stay 1, 2, 3, 4.
    np.testing.assert_array_equal(interp.values, [[1.0, 2.0], [3.0, 4.0]])


def test_values_keeps_nan_entries_in_place():
    values = np.array([[np.nan, 2.0], [3.0, np.nan]])

    result = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), values, fill_value=7.0).values

    # NaN entries are data on the grid, not outside points, so fill_value (7) does not replace them.
    np.testing.assert_array_equal(result, [[np.nan, 2.0], [3.0, np.nan]])


def test_values_belong_to_their_own_instance():
    grid = ([0.0, 1.0], [0.0, 1.0])
    first = LinearGridInterpolator(grid, [[1.0, 1.0], [1.0, 1.0]])
    second = LinearGridInterpolator(grid, [[2.0, 2.0], [2.0, 2.0]])

    np.testing.assert_array_equal(first.values, np.full((2, 2), 1.0))  # all ones as supplied
    np.testing.assert_array_equal(second.values, np.full((2, 2), 2.0))  # all twos as supplied


# NOT SETTLED: "Values on the grid" does not say whether `values` is an independent copy or shares memory with the caller's array and the interpolator; should mutating either one change later results?
