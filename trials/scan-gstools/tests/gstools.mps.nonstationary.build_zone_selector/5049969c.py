import types

import numpy as np
import pytest

from gstools.mps.nonstationary import build_zone_selector


# ASSUMPTION: the documentation does not define Zone. These tests use a minimal
# stand-in whose only attribute is `where`, holding a boolean mask of shape
# grid_shape. A setup failure here may reflect this assumption rather than a
# fault in the selector.
def _zone(mask):
    return types.SimpleNamespace(where=np.array(mask, dtype=bool))


def _pos(shape):
    # one flat coordinate array per dimension, each of length prod(shape)
    axes = [np.arange(n, dtype=float) for n in shape]
    return tuple(c.ravel() for c in np.meshgrid(*axes, indexing="ij"))


def _box(shape, index):
    mask = np.zeros(shape, dtype=bool)
    mask[index] = True
    return mask


def _check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.intp
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


def test_no_zones_selects_primary_everywhere():
    shape = (3, 4)
    result = build_zone_selector([], shape, _pos(shape))
    # no zone covers any cell, so all 3 * 4 = 12 cells are 0
    _check(result, np.zeros(shape, dtype=np.intp))


def test_single_zone_1d():
    shape = (6,)
    zones = [_zone(_box(shape, slice(2, 5)))]
    result = build_zone_selector(zones, shape, _pos(shape))
    # cells 2, 3, 4 belong to zones[0] -> 0 + 1 = 1; the rest are 0
    _check(result, np.array([0, 0, 1, 1, 1, 0], dtype=np.intp))


def test_two_zones_2d_non_square():
    shape = (3, 4)
    zones = [
        _zone(_box(shape, (0, slice(None)))),
        _zone(_box(shape, (2, slice(1, 3)))),
    ]
    result = build_zone_selector(zones, shape, _pos(shape))
    expected = np.array(
        [
            [1, 1, 1, 1],  # zones[0] -> 0 + 1 = 1
            [0, 0, 0, 0],  # uncovered -> 0
            [0, 2, 2, 0],  # zones[1] -> 1 + 1 = 2
        ],
        dtype=np.intp,
    )
    _check(result, expected)


def test_irregular_mask_keeps_cell_positions():
    shape = (2, 3)
    mask = [[False, True, False], [True, False, True]]
    result = build_zone_selector([_zone(mask)], shape, _pos(shape))
    # True cells -> 0 + 1 = 1, False cells -> 0
    _check(result, np.array([[0, 1, 0], [1, 0, 1]], dtype=np.intp))


def test_label_follows_list_order():
    shape = (4,)
    left = _zone(_box(shape, slice(0, 2)))
    right = _zone(_box(shape, slice(2, 4)))
    # [left, right]: left -> 0 + 1 = 1, right -> 1 + 1 = 2
    _check(
        build_zone_selector([left, right], shape, _pos(shape)),
        np.array([1, 1, 2, 2], dtype=np.intp),
    )
    # [right, left]: right -> 0 + 1 = 1, left -> 1 + 1 = 2
    _check(
        build_zone_selector([right, left], shape, _pos(shape)),
        np.array([2, 2, 1, 1], dtype=np.intp),
    )


def test_three_zones_3d():
    shape = (2, 3, 4)
    zones = [
        _zone(_box(shape, (0, 0, 0))),
        _zone(_box(shape, (1, 2, 3))),
        _zone(_box(shape, (0, 1, slice(None)))),
    ]
    result = build_zone_selector(zones, shape, _pos(shape))
    expected = np.zeros(shape, dtype=np.intp)
    expected[0, 0, 0] = 1  # zones[0] -> 0 + 1
    expected[1, 2, 3] = 2  # zones[1] -> 1 + 1
    expected[0, 1, :] = 3  # zones[2] -> 2 + 1
    _check(result, expected)


def test_many_zones_labels():
    shape = (10,)
    zones = [_zone(_box(shape, i)) for i in range(9)]
    result = build_zone_selector(zones, shape, _pos(shape))
    # cell i -> i + 1 for i = 0..8; cell 9 is uncovered -> 0
    _check(result, np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0], dtype=np.intp))


@pytest.mark.parametrize(
    "first, second",
    [
        (slice(0, 3), slice(2, 5)),  # share cell 2
        (slice(1, 4), slice(1, 4)),  # identical: share cells 1, 2, 3
        (slice(0, 6), slice(2, 3)),  # nested: share cell 2
        (slice(2, 3), slice(0, 6)),  # nested, reversed order
    ],
)
def test_overlap_raises(first, second):
    shape = (6,)
    zones = [_zone(_box(shape, first)), _zone(_box(shape, second))]
    with pytest.raises(ValueError):
        build_zone_selector(zones, shape, _pos(shape))


def test_overlap_between_first_and_last_zone_raises():
    shape = (3, 3)
    zones = [
        _zone(_box(shape, (0, slice(None)))),
        _zone(_box(shape, (1, slice(None)))),
        _zone(_box(shape, (slice(None), 2))),  # meets both rows in column 2
    ]
    with pytest.raises(ValueError):
        build_zone_selector(zones, shape, _pos(shape))


def test_inputs_are_not_modified():
    shape = (2, 2)
    zones = [_zone([[True, False], [False, False]])]
    pos = _pos(shape)
    before = tuple(p.copy() for p in pos)
    build_zone_selector(zones, shape, pos)
    np.testing.assert_array_equal(zones[0].where, [[True, False], [False, False]])
    for actual, original in zip(pos, before):
        np.testing.assert_array_equal(actual, original)


# NOT SETTLED: how a Zone states its region is not given, so which forms (boolean mask, predicate on pos, other) should `where` accept, and in what cell order relative to pos?
