import numpy as np
import pytest

from gstools.tools.geometric import format_unstruct_pos_shape


def make_pos(dim, n_points):
    # coordinate i of point j is 100 * i + j, so swapped axes or points show up
    return tuple(
        100.0 * i + np.arange(n_points, dtype=float) for i in range(dim)
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_dim_is_number_of_coordinates(dim):
    _, _, out_dim = format_unstruct_pos_shape(make_pos(dim, 5), (5,))
    # one coordinate array per spatial direction, so dim = len(pos)
    assert out_dim == dim
    assert isinstance(out_dim, (int, np.integer))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_coordinates_are_preserved(dim):
    out_pos, _, _ = format_unstruct_pos_shape(make_pos(dim, 4), (4,))
    assert len(out_pos) == dim
    for i in range(dim):
        assert isinstance(out_pos[i], np.ndarray)
        # 100*i + [0, 1, 2, 3]
        expected = np.array([100 * i, 100 * i + 1, 100 * i + 2, 100 * i + 3])
        np.testing.assert_allclose(out_pos[i], expected)


def test_position_is_returned_as_tuple():
    out_pos, _, _ = format_unstruct_pos_shape(make_pos(2, 4), (4,))
    # documented return type: tuple of numpy.ndarray
    assert isinstance(out_pos, tuple)


def test_list_coordinates_become_arrays():
    pos = ([1, 5, 2], [7, 3, 9])
    out_pos, _, out_dim = format_unstruct_pos_shape(pos, (3,))
    assert out_dim == 2  # two coordinate lists
    assert all(isinstance(p, np.ndarray) for p in out_pos)
    np.testing.assert_allclose(out_pos[0], [1, 5, 2])
    np.testing.assert_allclose(out_pos[1], [7, 3, 9])


@pytest.mark.parametrize("n_points", [2, 7])
def test_shape_of_single_field(n_points):
    _, shape, _ = format_unstruct_pos_shape(
        make_pos(2, n_points), (n_points,)
    )
    assert isinstance(shape, tuple)
    # one value per point: (n_points,)
    assert shape == (n_points,)


def test_single_field_with_stacked_check():
    _, shape, dim = format_unstruct_pos_shape(
        make_pos(3, 6), (6,), check_stacked_shape=True
    )
    # nothing is stacked, so one value for each of the 6 points
    assert shape == (6,)
    assert dim == 3  # x, y, z


def test_stacked_fields_keep_points_and_coordinates():
    # 3 stacked fields on 4 points: input shape (3, 4)
    out_pos, shape, dim = format_unstruct_pos_shape(
        make_pos(2, 4), (3, 4), check_stacked_shape=True
    )
    assert dim == 2  # x, y; the number of fields is not a spatial dimension
    assert isinstance(shape, tuple)
    assert shape[-1] == 4  # last axis runs over the 4 points
    assert len(out_pos) == 2
    np.testing.assert_allclose(out_pos[0], [0, 1, 2, 3])  # 100*0 + j
    np.testing.assert_allclose(out_pos[1], [100, 101, 102, 103])  # 100*1 + j


# LOOKS WRONG: the return value `pos` is called "The formatted structured position tuple", I would expect "unstructured", since the function formats unstructured positions.
# LOOKS WRONG: ValueError is raised when the position tuple doesn't match "the given dimension", but no dimension is an argument; I would expect it to refer to the given shape.
# NOT SETTLED: with stacked fields, e.g. shape (3, 4) on 4 points, is the returned shape the whole stacked shape (3, 4) or the shape of one field (4,)?
