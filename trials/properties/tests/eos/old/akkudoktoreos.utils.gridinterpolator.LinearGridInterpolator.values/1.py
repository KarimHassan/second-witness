# The method to test, as given in the outline, is the `values` property ("Values on the grid").
# These tests cover only that property. They are not evidence that interpolation is correct,
# because no evaluation method or call signature was shown.
import numpy as np
import pytest

from akkudoktoreos.utils.gridinterpolator import LinearGridInterpolator


def test_values_returns_ndarray_with_documented_shape():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 10.0])
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result = LinearGridInterpolator((x, y), data).values
    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 2)  # (len(x), len(y)) = (3, 2)


def test_values_match_input_without_transposing_or_reordering():
    x = np.array([-5.0, -1.0, 7.0])
    y = np.array([0.0, 0.5, 4.0, 100.0])
    # data[i, j] = 10*i + j, so every entry is unique
    data = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],  # i=0: 10*0 + j
            [10.0, 11.0, 12.0, 13.0],  # i=1: 10*1 + j
            [20.0, 21.0, 22.0, 23.0],  # i=2: 10*2 + j
        ]
    )
    result = LinearGridInterpolator((x, y), data).values
    np.testing.assert_array_equal(result, data)


def test_values_square_grid_is_not_transposed():
    data = [[1.0, 2.0], [3.0, 4.0]]
    result = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), data).values
    assert result[0, 1] == 2.0  # data[0][1] = 2
    assert result[1, 0] == 3.0  # data[1][0] = 3


def test_values_from_nested_lists_is_ndarray():
    result = LinearGridInterpolator(([1.0, 2.0], [3.0, 4.0, 5.0]), [[1, 2, 3], [4, 5, 6]]).values
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 3)  # (2 x-points, 3 y-points)
    np.testing.assert_array_equal(result, [[1, 2, 3], [4, 5, 6]])  # same numbers as input


def test_values_preserve_fractional_negative_and_large_numbers():
    data = np.array([[-1.25, 0.0], [3.5e9, 1.0e-9]])
    result = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), data).values
    np.testing.assert_array_equal(result, data)  # stored values are the given values


@pytest.mark.parametrize("fill_value", [np.nan, -999.0, None])
def test_values_do_not_depend_on_fill_value(fill_value):
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), data, fill_value=fill_value).values
    # fill_value applies only to points outside the grid, not to grid values
    np.testing.assert_array_equal(result, data)


def test_values_repeated_access_gives_same_result():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    interpolator = LinearGridInterpolator(([0.0, 1.0], [0.0, 1.0]), data)
    first = interpolator.values
    second = interpolator.values
    np.testing.assert_array_equal(first, data)
    np.testing.assert_array_equal(second, data)
