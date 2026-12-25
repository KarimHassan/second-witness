import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator

# Method under test: the `values` property ("Values on the grid.").

X = np.array([0.0, 1.0, 3.0])  # 3 points on axis 0
Y = np.array([10.0, 20.0, 25.0, 40.0])  # 4 points on axis 1


def make_values():
    # Non-square and asymmetric, so a transpose or reorder is detectable.
    return np.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # x = 0
            [5.0, 7.0, 11.0, 13.0],  # x = 1
            [-17.0, 19.5, 0.0, 23.25],  # x = 3
        ]
    )


def test_values_returns_ndarray():
    interp = LinearGridInterpolator((X, Y), make_values())
    assert isinstance(interp.values, np.ndarray)


def test_values_shape_matches_grid_lengths():
    interp = LinearGridInterpolator((X, Y), make_values())
    assert interp.values.shape == (3, 4)  # (len(X), len(Y)) = (3, 4)


def test_values_equal_input():
    interp = LinearGridInterpolator((X, Y), make_values())
    expected = make_values()  # the values supplied on the grid, unchanged
    np.testing.assert_array_equal(interp.values, expected)


def test_values_index_order_is_axis0_then_axis1():
    interp = LinearGridInterpolator((X, Y), make_values())
    assert interp.values[2, 1] == 19.5  # x = X[2] = 3, y = Y[1] = 20
    assert interp.values[1, 2] == 11.0  # x = X[1] = 1, y = Y[2] = 25
    assert interp.values[0, 3] == 4.0  # x = X[0] = 0, y = Y[3] = 40


def test_values_from_nested_lists():
    interp = LinearGridInterpolator(([0, 1], [0, 1, 2]), [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]])
    assert isinstance(interp.values, np.ndarray)
    expected = np.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]])  # input rows, shape (2, 3)
    np.testing.assert_array_equal(interp.values, expected)


def test_values_from_integers_are_numerically_equal():
    interp = LinearGridInterpolator(([0, 1], [0, 1]), np.array([[1, 2], [3, 4]]))
    expected = np.array([[1, 2], [3, 4]])  # same numbers as supplied
    np.testing.assert_array_equal(interp.values, expected)


def test_values_minimum_grid_size():
    interp = LinearGridInterpolator(([-1.0, 1.0], [5.0, 6.0]), [[-3.0, 0.5], [2.0, 8.0]])
    assert interp.values.shape == (2, 2)  # two points per axis
    np.testing.assert_array_equal(interp.values, [[-3.0, 0.5], [2.0, 8.0]])  # as supplied


@pytest.mark.parametrize("fill_value", [np.nan, 0.0, -999.0, None])
def test_values_not_affected_by_fill_value(fill_value):
    interp = LinearGridInterpolator((X, Y), make_values(), fill_value=fill_value)
    # fill_value applies only to points outside the grid, not to the grid values
    np.testing.assert_array_equal(interp.values, make_values())


def test_values_preserves_nan_entries():
    data = make_values()
    data[1, 1] = np.nan
    interp = LinearGridInterpolator((X, Y), data)
    expected = make_values()
    expected[1, 1] = np.nan  # the NaN stays at x = 1, y = 20
    np.testing.assert_array_equal(interp.values, expected)


def test_values_unchanged_after_reading_grid():
    interp = LinearGridInterpolator((X, Y), make_values())
    _ = interp.grid
    np.testing.assert_array_equal(interp.values, make_values())  # as supplied


def test_values_independent_between_instances():
    first = LinearGridInterpolator((X, Y), make_values())
    second = LinearGridInterpolator((X, Y), 2.0 * make_values())
    np.testing.assert_array_equal(first.values, make_values())  # 1 * data
    np.testing.assert_array_equal(second.values, 2.0 * make_values())  # 2 * data


# NOT SETTLED: the documentation does not say whether `values` is a copy or shares memory with the input, so should later changes to the caller's array (or to the returned array) affect the interpolator?
