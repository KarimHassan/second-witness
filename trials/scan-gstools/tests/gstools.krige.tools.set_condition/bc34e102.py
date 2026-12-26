import numpy as np
import pytest

from gstools.krige.tools import set_condition


def _check(result, expected_pos, expected_val):
    cond_pos, cond_val = result
    assert len(cond_pos) == len(expected_pos)
    for actual, expected in zip(cond_pos, expected_pos):
        np.testing.assert_allclose(
            np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        )
    np.testing.assert_allclose(
        np.asarray(cond_val, dtype=float),
        np.asarray(expected_val, dtype=float),
    )


def _assert_all_finite(cond_pos, cond_val):
    for coord in cond_pos:
        assert np.all(np.isfinite(coord))
    assert np.all(np.isfinite(cond_val))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_finite_data_is_returned_unchanged(dim):
    coords = (
        np.array([0.3, 1.9, 1.1, 4.7]),
        np.array([1.2, 0.6, 3.2, 1.4]),
        np.array([2.0, 2.5, 0.5, 3.5]),
    )[:dim]
    val = np.array([0.47, 0.56, 0.74, 1.47])
    # no nan anywhere, so all 4 points remain in their original order
    _check(set_condition(coords, val, dim), coords, val)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_returned_positions_are_a_list_with_one_entry_per_dimension(dim):
    coords = tuple(np.array([1.0, 2.0, 3.0]) + i for i in range(dim))
    cond_pos, _ = set_condition(coords, np.array([4.0, 5.0, 6.0]), dim)
    assert isinstance(cond_pos, list)
    # one coordinate array for each of the dim axes
    assert len(cond_pos) == dim


def test_returned_values_are_numpy_array():
    _, cond_val = set_condition(
        (np.array([1.0, 2.0]),), np.array([3.0, 4.0]), 1
    )
    assert isinstance(cond_val, np.ndarray)


def test_nan_value_is_ignored_1d():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    val = np.array([10.0, np.nan, 30.0, 40.0])
    result = set_condition((x,), val, 1)
    # index 1 has a nan value, so indices 0, 2, 3 remain
    _check(result, ([0.0, 2.0, 3.0],), [10.0, 30.0, 40.0])
    _assert_all_finite(*result)


def test_nan_values_drop_matching_positions_3d():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    z = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    val = np.array([np.nan, 1.5, 2.5, np.nan, 4.5])
    result = set_condition((x, y, z), val, 3)
    # indices 0 and 3 have nan values, so indices 1, 2, 4 remain
    _check(
        result,
        ([1.0, 2.0, 4.0], [6.0, 7.0, 9.0], [11.0, 12.0, 14.0]),
        [1.5, 2.5, 4.5],
    )
    _assert_all_finite(*result)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_non_finite_position_drops_whole_point(axis, bad):
    coords = [
        np.array([0.0, 1.0, 2.0]),
        np.array([3.0, 4.0, 5.0]),
        np.array([6.0, 7.0, 8.0]),
    ]
    coords[axis][1] = bad
    val = np.array([10.0, 20.0, 30.0])
    result = set_condition(tuple(coords), val, 3)
    # point 1 has a non-finite coordinate, so points 0 and 2 remain
    _check(result, ([0.0, 2.0], [3.0, 5.0], [6.0, 8.0]), [10.0, 30.0])
    _assert_all_finite(*result)


def test_nan_in_positions_and_values_are_combined():
    x = np.array([0.0, np.nan, 2.0, 3.0, 4.0])
    y = np.array([5.0, 6.0, 7.0, np.nan, 9.0])
    val = np.array([10.0, 20.0, np.nan, 40.0, 50.0])
    result = set_condition((x, y), val, 2)
    # drop 1 (nan x), 2 (nan value), 3 (nan y), so 0 and 4 remain
    _check(result, ([0.0, 4.0], [5.0, 9.0]), [10.0, 50.0])
    _assert_all_finite(*result)


@pytest.mark.parametrize("given, dim", [(1, 2), (1, 3), (2, 3), (2, 1), (3, 2)])
def test_dimension_mismatch_raises_value_error(given, dim):
    coords = tuple(np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + i for i in range(given))
    val = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # the number of coordinate arrays (given) differs from dim
    with pytest.raises(ValueError):
        set_condition(coords, val, dim)


# LOOKS WRONG: `dim` is documented as "int, optional", but I would expect it to be required (or to have a documented default), because the signature `set_condition(cond_pos, cond_val, dim)` gives it none.
