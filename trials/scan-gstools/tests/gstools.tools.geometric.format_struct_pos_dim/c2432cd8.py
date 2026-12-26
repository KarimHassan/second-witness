import numpy as np
import pytest

from gstools.tools.geometric import format_struct_pos_dim


def _check(result, expected_axes, expected_shape):
    pos, shape = result
    assert isinstance(pos, tuple)
    assert isinstance(shape, tuple)
    assert shape == expected_shape
    assert len(pos) == len(expected_axes)
    for axis, expected in zip(pos, expected_axes):
        assert isinstance(axis, np.ndarray)
        np.testing.assert_array_equal(axis, expected)


def test_one_dimension():
    x = np.array([0.0, 1.5, 4.0, 9.0])
    # one axis with 4 points -> shape (4,)
    _check(format_struct_pos_dim((x,), 1), [x], (4,))


def test_two_dimensions():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    # 3 points along x, 5 along y -> shape (3, 5)
    _check(format_struct_pos_dim((x, y), 2), [x, y], (3, 5))


def test_three_dimensions():
    x = np.array([0.0, 1.0])
    y = np.array([2.0, 3.0, 4.0])
    z = np.array([5.0, 6.0, 7.0, 8.0])
    # axis lengths 2, 3, 4 -> shape (2, 3, 4)
    _check(format_struct_pos_dim((x, y, z), 3), [x, y, z], (2, 3, 4))


def test_four_dimensions():
    axes = (
        np.arange(2.0),
        np.arange(3.0),
        np.arange(4.0),
        np.arange(5.0),
    )
    # axis lengths 2, 3, 4, 5 -> shape (2, 3, 4, 5)
    _check(format_struct_pos_dim(axes, 4), axes, (2, 3, 4, 5))


def test_lists_are_converted_to_arrays():
    pos = ([0, 1, 2], [3, 4])
    # axis lengths 3, 2 -> shape (3, 2)
    _check(format_struct_pos_dim(pos, 2), [[0, 1, 2], [3, 4]], (3, 2))


def test_unsorted_and_negative_coordinates_are_preserved():
    x = np.array([3.0, -1.0, 2.0])
    y = np.array([-5.0, -7.0])
    # axis lengths 3, 2 -> shape (3, 2); coordinates keep their order
    _check(format_struct_pos_dim((x, y), 2), [x, y], (3, 2))


def test_input_arrays_are_not_modified():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([3.0, 4.0])
    format_struct_pos_dim((x, y), 2)
    np.testing.assert_array_equal(x, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(y, [3.0, 4.0])


@pytest.mark.parametrize(
    "n_axes, dim",
    [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (4, 3)],
)
def test_mismatched_dimension_raises(n_axes, dim):
    pos = tuple(np.array([0.0, 1.0, 2.0]) for _ in range(n_axes))
    with pytest.raises(ValueError):
        format_struct_pos_dim(pos, dim)


# NOT SETTLED: for dim=1, a bare 1D array instead of a one-element tuple could be accepted as the single axis or rejected as a mismatch; should it be accepted?
