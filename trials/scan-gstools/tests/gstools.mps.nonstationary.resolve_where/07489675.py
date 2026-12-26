import numpy as np
import pytest

from gstools.mps.nonstationary import resolve_where

# "One flat coordinate array per dimension" is read as one entry per grid node,
# flattened in NumPy's default (C, row-major) order.


def _grid_pos(*axes):
    """Flat coordinate arrays, one per dimension, for a structured grid."""
    return tuple(m.ravel() for m in np.meshgrid(*axes, indexing="ij"))


def _assert_mask(result, expected):
    expected = np.array(expected, dtype=bool)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.bool_
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


def test_boolean_mask_1d_is_returned_as_region():
    mask = np.array([True, False, False, True])
    pos = (np.arange(4.0),)
    # the given mask is the region: nodes 0 and 3
    _assert_mask(resolve_where(mask, (4,), pos), [True, False, False, True])


def test_boolean_mask_2d_is_returned_as_region():
    mask = np.array([[True, False, False], [False, True, True]])
    pos = _grid_pos(np.arange(2.0), np.arange(3.0))
    # the given mask is the region: (0,0), (1,1), (1,2)
    _assert_mask(
        resolve_where(mask, (2, 3), pos),
        [[True, False, False], [False, True, True]],
    )


@pytest.mark.parametrize("value", [True, False])
def test_uniform_boolean_mask(value):
    mask = np.full((3, 2), value)
    pos = _grid_pos(np.arange(3.0), np.arange(2.0))
    # all 3 * 2 = 6 entries equal the given value
    _assert_mask(resolve_where(mask, (3, 2), pos), [[value] * 2] * 3)


def test_boolean_mask_is_not_modified():
    mask = np.array([[True, False], [False, True]])
    pos = _grid_pos(np.arange(2.0), np.arange(2.0))
    resolve_where(mask, (2, 2), pos)
    # resolving a region leaves the input as [[T, F], [F, T]]
    np.testing.assert_array_equal(mask, [[True, False], [False, True]])


def test_callable_1d():
    pos = (np.array([0.0, 1.0, 2.0, 3.0, 4.0]),)
    result = resolve_where(lambda x: x > 2.0, (5,), pos)
    # 0>2 F, 1>2 F, 2>2 F, 3>2 T, 4>2 T
    _assert_mask(result, [False, False, False, True, True])


def test_callable_uses_coordinate_values_not_indices():
    pos = (np.array([10.0, 12.5, 15.0, 17.5]),)
    result = resolve_where(lambda x: x < 14.0, (4,), pos)
    # 10<14 T, 12.5<14 T, 15<14 F, 17.5<14 F
    _assert_mask(result, [True, True, False, False])


def test_callable_2d_first_dimension():
    pos = _grid_pos(np.arange(2.0), np.arange(3.0))
    result = resolve_where(lambda x, y: x > 0.5, (2, 3), pos)
    # row x=0: 0>0.5 F for all y; row x=1: 1>0.5 T for all y
    _assert_mask(result, [[False, False, False], [True, True, True]])


def test_callable_2d_second_dimension():
    pos = _grid_pos(np.arange(2.0), np.arange(3.0))
    result = resolve_where(lambda x, y: y >= 1.0, (2, 3), pos)
    # y = 0, 1, 2 -> F, T, T in every row
    _assert_mask(result, [[False, True, True], [False, True, True]])


def test_callable_2d_both_dimensions():
    pos = _grid_pos(np.array([0.0, 10.0, 20.0]), np.array([0.0, 1.0]))
    result = resolve_where(lambda x, y: x + y > 10.0, (3, 2), pos)
    # x=0:  0+0=0 F,   0+1=1 F
    # x=10: 10+0=10 F, 10+1=11 T
    # x=20: 20+0=20 T, 20+1=21 T
    _assert_mask(result, [[False, False], [False, True], [True, True]])


def test_callable_3d():
    pos = _grid_pos(np.arange(2.0), np.arange(3.0), np.arange(4.0))
    result = resolve_where(
        lambda x, y, z: (x == 1) & (y == 2) & (z == 3), (2, 3, 4), pos
    )
    # only node (1, 2, 3) satisfies all three conditions
    expected = np.zeros((2, 3, 4), dtype=bool)
    expected[1, 2, 3] = True
    _assert_mask(result, expected)


def test_callable_receives_pos_as_separate_arguments():
    pos = _grid_pos(np.array([1.0, 2.0]), np.array([5.0, 6.0, 7.0]))
    seen = []

    def where(*args):
        seen.append([np.array(a) for a in args])
        return np.ones(args[0].shape, dtype=bool)

    result = resolve_where(where, (2, 3), pos)
    assert seen
    # f(*pos): 2 arguments, each with 2 * 3 = 6 entries
    assert len(seen[0]) == 2
    np.testing.assert_array_equal(seen[0][0], [1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(seen[0][1], [5, 6, 7, 5, 6, 7])
    # the callable is True everywhere
    _assert_mask(result, [[True] * 3] * 2)


def test_callable_and_equivalent_mask_agree():
    pos = _grid_pos(np.arange(3.0), np.arange(3.0))
    mask = np.array(
        # x == y holds on the diagonal only
        [[True, False, False], [False, True, False], [False, False, True]]
    )
    from_callable = resolve_where(lambda x, y: x == y, (3, 3), pos)
    from_mask = resolve_where(mask, (3, 3), pos)
    _assert_mask(from_callable, mask)
    _assert_mask(from_mask, mask)
