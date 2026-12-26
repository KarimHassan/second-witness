import numpy as np
import pytest

from gstools.field.pgs import PGS

SHAPES = {1: (25,), 2: (20, 30), 3: (10, 15, 20)}
GRIDS = {1: (200,), 2: (15, 18), 3: (7, 8, 9)}


def make_case(dim, seed=1234):
    """Build a PGS and use the values of its own fields as positions."""
    rng = np.random.default_rng(seed)
    fields = [rng.standard_normal(GRIDS[dim]) for _ in range(dim)]
    pgs = PGS(dim, fields[0] if dim == 1 else fields)
    # one row per field dimension, one column per mesh point
    pos = np.array([field.ravel() for field in fields])
    return pgs, pos


def transform(pgs, shape, pos):
    # pass a copy, so that one call cannot influence the next one
    return pgs.transform_coords(shape, pos.copy())


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_returns_one_index_array_per_dimension(dim):
    pgs, pos = make_case(dim)
    result = transform(pgs, SHAPES[dim], pos)
    # dim coordinates in, so dim index arrays out
    assert len(result) == dim
    for axis_indices in result:
        # one index per mesh point: prod(GRIDS[dim])
        assert np.shape(axis_indices) == (pos.shape[1],)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_results_are_integers(dim):
    pgs, pos = make_case(dim)
    for axis_indices in transform(pgs, SHAPES[dim], pos):
        assert np.issubdtype(np.asarray(axis_indices).dtype, np.integer)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_field_values_give_valid_lithotype_indices(dim):
    pgs, pos = make_case(dim)
    result = transform(pgs, SHAPES[dim], pos)
    for axis_indices, size in zip(result, SHAPES[dim]):
        # valid indices of an axis with `size` cells are 0 ... size - 1
        assert np.min(axis_indices) >= 0
        assert np.max(axis_indices) <= size - 1


def test_result_can_index_a_lithotype_field():
    pgs, pos = make_case(2)
    lithotypes = np.arange(20 * 30).reshape(SHAPES[2])
    result = transform(pgs, lithotypes.shape, pos)
    # one lithotype value for each of the 15 * 18 = 270 mesh points
    assert lithotypes[tuple(result)].shape == (270,)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_indices_preserve_the_ordering_along_each_axis(dim):
    pgs, pos = make_case(dim)
    result = transform(pgs, SHAPES[dim], pos)
    for values, axis_indices in zip(pos, result):
        steps = np.diff(np.asarray(axis_indices)[np.argsort(values)])
        # either orientation of the axis is accepted
        assert np.all(steps >= 0) or np.all(steps <= 0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_smallest_and_largest_values_get_different_indices(dim):
    pgs, pos = make_case(dim)
    result = transform(pgs, SHAPES[dim], pos)
    for values, axis_indices in zip(pos, result):
        assert axis_indices[np.argmin(values)] != axis_indices[np.argmax(values)]


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_transformation_acts_point_by_point(dim):
    pgs, pos = make_case(dim)
    order = np.random.default_rng(99).permutation(pos.shape[1])
    original = transform(pgs, SHAPES[dim], pos)
    shuffled = transform(pgs, SHAPES[dim], pos[:, order])
    for first, second in zip(original, shuffled):
        # reordering the points must reorder the indices in the same way
        np.testing.assert_array_equal(np.asarray(first)[order], second)


def test_axes_are_transformed_independently():
    pgs, pos = make_case(2)
    changed = pos.copy()
    changed[1] = changed[1, ::-1]
    original = transform(pgs, SHAPES[2], pos)
    result = transform(pgs, SHAPES[2], changed)
    # the first coordinate is unchanged, so its indices are unchanged
    np.testing.assert_array_equal(original[0], result[0])
    # the second coordinate is reversed, so its indices are reversed
    np.testing.assert_array_equal(np.asarray(original[1])[::-1], result[1])


# LOOKS WRONG: the return value is typed as a `list` but described as "the transformed position tuple"; I would expect one container type to be named, so the tests accept any sequence.
# NOT SETTLED: the docs give no rule from field value to index (axis limits, spacing, rounding, orientation); which lithotype cell should a given field value fall into?
