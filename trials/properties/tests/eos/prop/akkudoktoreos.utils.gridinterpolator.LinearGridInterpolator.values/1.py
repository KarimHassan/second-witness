# The outline puts the `values` property last, so it is the method under test.
# No evaluation method or its signature is shown, so interpolation is not called here.
import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator


def test_values_is_ndarray_with_documented_shape():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0])
    v = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result = LinearGridInterpolator((x, y), v).values
    assert isinstance(result, np.ndarray)
    # shape = (len(x), len(y)) = (3, 2)
    assert result.shape == (3, 2)


def test_values_returns_the_values_on_the_grid():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0])
    v = np.array([[1.5, -2.0], [0.0, 4.25], [1000.0, -6.5]])
    result = LinearGridInterpolator((x, y), v).values
    # values on the grid are exactly the supplied table; no arithmetic applies
    expected = np.array([[1.5, -2.0], [0.0, 4.25], [1000.0, -6.5]])
    np.testing.assert_array_equal(result, expected)


def test_values_from_nested_lists():
    result = LinearGridInterpolator(([0, 1], [0, 1, 2]), [[1, 2, 3], [4, 5, 6]]).values
    assert isinstance(result, np.ndarray)
    # 2 x-points by 3 y-points, same numbers as the nested list
    np.testing.assert_array_equal(result, np.array([[1, 2, 3], [4, 5, 6]]))


def test_values_first_axis_follows_first_grid_coordinate():
    x = np.array([1.0, 2.0, 5.0])
    y = np.array([0.0, 3.0, 4.0, 9.0])
    # v[i, j] = 100 * x[i] + y[j]
    v = 100.0 * x[:, None] + y[None, :]
    interp = LinearGridInterpolator((x, y), v)
    assert interp.values.shape == (3, 4)
    # x[2] = 5, y[1] = 3: 100 * 5 + 3 = 503
    assert interp.values[2, 1] == 503.0
    # x[0] = 1, y[3] = 9: 100 * 1 + 9 = 109
    assert interp.values[0, 3] == 109.0


@pytest.mark.parametrize("fill_value", [np.nan, 0.0, -999.0, None])
def test_values_not_affected_by_fill_value(fill_value):
    v = [[1.0, 2.0], [3.0, 4.0]]
    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), v, fill_value=fill_value)
    # fill_value applies only to points outside the grid, so the table is unchanged
    np.testing.assert_array_equal(interp.values, np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_values_belong_to_their_own_instance():
    grid = ([0.0, 1.0], [0.0, 1.0])
    first = LinearGridInterpolator(grid, [[1.0, 2.0], [3.0, 4.0]])
    second = LinearGridInterpolator(grid, [[10.0, 20.0], [30.0, 40.0]])
    # each instance returns its own supplied table
    np.testing.assert_array_equal(first.values, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(second.values, np.array([[10.0, 20.0], [30.0, 40.0]]))


def test_values_repeated_access_is_consistent():
    interp = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), [[5.0, 6.0], [7.0, 8.0]])
    # reading a property does not change the table
    expected = np.array([[5.0, 6.0], [7.0, 8.0]])
    np.testing.assert_array_equal(interp.values, expected)
    np.testing.assert_array_equal(interp.values, expected)


# NOT SETTLED: the values property may be a copy or a view of the caller's array; should later changes to the input or the returned array affect the interpolator?
