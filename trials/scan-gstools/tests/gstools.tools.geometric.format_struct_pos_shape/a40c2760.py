import numpy as np
import pytest

from gstools.tools.geometric import format_struct_pos_shape


def _check_pos(result, expected):
    assert isinstance(result, tuple)
    assert len(result) == len(expected)
    for res, exp in zip(result, expected):
        assert isinstance(res, np.ndarray)
        np.testing.assert_allclose(res, exp)


def test_1d_tuple():
    x = np.array([0.0, 1.0, 2.5, 4.0, 7.0])
    pos, shape, dim = format_struct_pos_shape((x,), (5,))
    _check_pos(pos, [x])
    assert shape == (5,)  # len(x) = 5
    assert dim == 1  # one axis
    assert isinstance(shape, tuple)
    assert isinstance(dim, int)


def test_2d_grid():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0, 30.0, 40.0])
    pos, shape, dim = format_struct_pos_shape((x, y), (3, 4))
    _check_pos(pos, [x, y])
    assert shape == (3, 4)  # (len(x), len(y)) = (3, 4)
    assert dim == 2  # x and y
    assert isinstance(shape, tuple)
    assert isinstance(dim, int)


def test_3d_grid():
    x = np.linspace(0.0, 1.0, 2)
    y = np.linspace(-1.0, 1.0, 3)
    z = np.linspace(5.0, 9.0, 5)
    pos, shape, dim = format_struct_pos_shape((x, y, z), (2, 3, 5))
    _check_pos(pos, [x, y, z])
    assert shape == (2, 3, 5)  # (len(x), len(y), len(z))
    assert dim == 3  # x, y and z


def test_iterable_of_lists_is_converted_to_tuple_of_arrays():
    pos, shape, dim = format_struct_pos_shape(
        [[0, 1], [2, 3, 4]], (2, 3)
    )
    _check_pos(pos, [[0, 1], [2, 3, 4]])
    assert shape == (2, 3)  # axis lengths 2 and 3
    assert dim == 2  # two axes


def test_non_monotonic_axes_keep_their_order():
    x = [3.0, -1.0, 2.0]
    y = [5.0, 0.0]
    pos, shape, dim = format_struct_pos_shape((x, y), (3, 2))
    _check_pos(pos, [x, y])
    assert shape == (3, 2)  # axis lengths 3 and 2
    assert dim == 2  # two axes


def test_unstacked_shape_with_stack_check_keeps_positions_and_dim():
    x = [0.0, 1.0, 2.0]
    y = [0.0, 1.0, 2.0, 3.0]
    pos, _, dim = format_struct_pos_shape(
        (x, y), (3, 4), check_stacked_shape=True
    )
    _check_pos(pos, [x, y])
    assert dim == 2  # two axes


def test_too_many_field_dimensions_raises():
    # 2 position axes, but a 3D field with 3 * 4 * 5 = 60 points, not 12
    with pytest.raises(ValueError):
        format_struct_pos_shape(([0, 1, 2], [0, 1, 2, 3]), (3, 4, 5))


def test_too_few_field_dimensions_raises():
    # 3 position axes (2 * 3 * 4 = 24 points), but a 1D field of 5 points
    with pytest.raises(ValueError):
        format_struct_pos_shape(([0, 1], [0, 1, 2], [0, 1, 2, 3]), (5,))


# LOOKS WRONG: "Raises ValueError when position tuple doesn't match the given dimension", I would expect "the given shape", because the signature takes no dimension argument.

# NOT SETTLED: the layout of stacked fields. Is the number of fields the first or last axis of `shape`, and does the returned shape include it (also as 1 for a single field)?
# NOT SETTLED: a `shape` with the right number of axes but wrong lengths, such as (4, 3) for axes of length 3 and 4. Should it raise, or be returned as given or replaced by the grid shape?
