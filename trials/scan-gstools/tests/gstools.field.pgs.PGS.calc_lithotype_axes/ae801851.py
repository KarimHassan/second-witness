import numpy as np
import pytest

from gstools.field.pgs import PGS


def _axis(pos, dim, d):
    """Return axis d, accepting a flat or nested result for dim == 1."""
    if dim == 1:
        return np.asarray(pos, dtype=float).reshape(-1)
    return np.asarray(pos[d], dtype=float)


def _check_axis(axis, length, centroid, low, high):
    assert axis.shape == (length,)
    assert np.all(np.isfinite(axis))
    # centroid of the correlations is at the center of the axis
    assert (axis.min() + axis.max()) / 2 == pytest.approx(centroid, abs=1e-8)
    # the axis holds all values of its field
    assert axis.min() <= low + 1e-8
    assert axis.max() >= high - 1e-8


def test_1d_skewed_field_is_centred_on_mean_and_covered():
    field = np.array([0.0, 0.0, 0.0, 4.0])
    pos = PGS(1, field).calc_lithotype_axes((11,))
    # centroid = (0+0+0+4)/4 = 1; range [0, 4] (midrange 2 is not the centroid)
    _check_axis(_axis(pos, 1, 0), 11, centroid=1.0, low=0.0, high=4.0)


def test_2d_each_axis_uses_its_own_field():
    field_x = np.array([[0.0, 0.0], [0.0, 4.0]])
    field_y = np.array([[10.0, 18.0], [18.0, 18.0]])
    pos = PGS(2, [field_x, field_y]).calc_lithotype_axes((21, 31))
    # x centroid = (0+0+0+4)/4 = 1; range [0, 4]
    _check_axis(_axis(pos, 2, 0), 21, centroid=1.0, low=0.0, high=4.0)
    # y centroid = (10+18+18+18)/4 = 64/4 = 16; range [10, 18]
    _check_axis(_axis(pos, 2, 1), 31, centroid=16.0, low=10.0, high=18.0)


def test_2d_all_negative_values():
    field_x = np.array([[-9.0, -3.0], [-3.0, -1.0]])
    field_y = np.array([[-20.0, -20.0], [-20.0, -12.0]])
    pos = PGS(2, [field_x, field_y]).calc_lithotype_axes((15, 15))
    # x centroid = (-9-3-3-1)/4 = -16/4 = -4; range [-9, -1]
    _check_axis(_axis(pos, 2, 0), 15, centroid=-4.0, low=-9.0, high=-1.0)
    # y centroid = (-20-20-20-12)/4 = -72/4 = -18; range [-20, -12]
    _check_axis(_axis(pos, 2, 1), 15, centroid=-18.0, low=-20.0, high=-12.0)


def test_3d_axes():
    base = np.array([0.0, 0, 0, 0, 0, 0, 0, 8]).reshape(2, 2, 2)
    fields = [base, base + 5.0, -2.0 * base]
    pos = PGS(3, fields).calc_lithotype_axes((7, 9, 11))
    # centroid = 8/8 = 1; range [0, 8]
    _check_axis(_axis(pos, 3, 0), 7, centroid=1.0, low=0.0, high=8.0)
    # centroid = 1+5 = 6; range [5, 13]
    _check_axis(_axis(pos, 3, 1), 9, centroid=6.0, low=5.0, high=13.0)
    # centroid = -2*1 = -2; range [-16, 0]
    _check_axis(_axis(pos, 3, 2), 11, centroid=-2.0, low=-16.0, high=0.0)


def test_unstructured_fields():
    field_x = np.array([1.0, 2.0, 3.0, 4.0, 15.0])
    field_y = np.array([-6.0, 0.0, 1.0, 2.0, 3.0])
    pos = PGS(2, [field_x, field_y]).calc_lithotype_axes((13, 17))
    # x centroid = (1+2+3+4+15)/5 = 25/5 = 5; range [1, 15]
    _check_axis(_axis(pos, 2, 0), 13, centroid=5.0, low=1.0, high=15.0)
    # y centroid = (-6+0+1+2+3)/5 = 0/5 = 0; range [-6, 3]
    _check_axis(_axis(pos, 2, 1), 17, centroid=0.0, low=-6.0, high=3.0)


def test_random_skewed_fields_are_covered():
    rng = np.random.default_rng(1234)
    fields = [rng.exponential(size=(20, 30)), rng.normal(3.0, 2.0, (20, 30))]
    pos = PGS(2, fields).calc_lithotype_axes((40, 50))
    for d, length in enumerate((40, 50)):
        # expected centre = arithmetic mean of the field; range = [min, max]
        _check_axis(
            _axis(pos, 2, d),
            length,
            centroid=fields[d].mean(),
            low=fields[d].min(),
            high=fields[d].max(),
        )


def test_returns_numpy_array():
    field_x = np.array([[0.0, 1.0], [2.0, 3.0]])
    field_y = np.array([[3.0, 1.0], [2.0, 0.0]])
    pos = PGS(2, [field_x, field_y]).calc_lithotype_axes((5, 5))
    # documented return type is numpy.ndarray
    assert isinstance(pos, np.ndarray)


# NOT SETTLED: the axes must hold all values around the centroid, but no extent or spacing is given; how is the half-width chosen (per axis or shared, with or without padding), and are the points evenly spaced, ascending, and endpoints or cell centres?
