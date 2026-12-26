import numpy as np
import pytest

from gstools import DEGREE_SCALE, KM_SCALE, RADIAN_SCALE
from gstools.variogram.binning import standard_bins


def _points_2d():
    # 8 points with bounding box [0, 3] x [0, 4]
    x = np.array([0.0, 3.0, 0.0, 3.0, 1.0, 2.0, 1.5, 0.5])
    y = np.array([0.0, 0.0, 4.0, 4.0, 1.0, 2.0, 3.0, 0.5])
    return x, y


def _points_latlon():
    # 8 points given as (lat, lon) in degrees
    lat = np.array([0.0, 10.0, 20.0, 30.0, 5.0, 15.0, 25.0, 12.0])
    lon = np.array([0.0, 40.0, 10.0, 30.0, 25.0, 5.0, 35.0, 20.0])
    return lat, lon


def _check_edges(bins, bin_no, max_dist):
    assert isinstance(bins, np.ndarray)
    assert bins.ndim == 1
    # n bins are bounded by n + 1 edges
    assert bins.shape == (bin_no + 1,)
    assert np.all(np.diff(bins) > 0)
    assert bins[0] >= 0
    assert bins[-1] == pytest.approx(max_dist)


def test_explicit_bin_no_and_max_dist_without_pos():
    bins = standard_bins(bin_no=7, max_dist=14.0)
    # 7 bins -> 8 edges, cut off at 14
    _check_edges(bins, 7, 14.0)


def test_explicit_values_override_defaults_from_pos():
    bins = standard_bins(_points_2d(), dim=2, bin_no=6, max_dist=12.0)
    # 6 bins -> 7 edges, cut off at 12
    _check_edges(bins, 6, 12.0)


def test_default_bins_2d_unstructured():
    bins = standard_bins(_points_2d(), dim=2)
    # Sturges: 1 + log2(8) = 4 bins
    # box diameter sqrt(3**2 + 4**2) = 5, max_dist = 5 / 3
    _check_edges(bins, 4, 5.0 / 3.0)


def test_default_bins_1d():
    x = np.linspace(0.0, 30.0, 16)
    bins = standard_bins((x,), dim=1)
    # Sturges: 1 + log2(16) = 5 bins
    # box diameter 30 - 0 = 30, max_dist = 30 / 3 = 10
    _check_edges(bins, 5, 10.0)


def test_default_bins_3d():
    x = np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0])
    y = np.array([0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 3.0, 3.0])
    z = np.array([0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0])
    bins = standard_bins((x, y, z), dim=3)
    # Sturges: 1 + log2(8) = 4 bins
    # box diameter sqrt(2**2 + 3**2 + 6**2) = 7, max_dist = 7 / 3
    _check_edges(bins, 4, 7.0 / 3.0)


def test_default_max_dist_with_shifted_coordinates():
    x, y = _points_2d()
    bins = standard_bins((x + 100.0, y - 50.0), dim=2)
    # shifting keeps the box diameter at 5, max_dist = 5 / 3
    _check_edges(bins, 4, 5.0 / 3.0)


def test_only_bin_no_given():
    bins = standard_bins(_points_2d(), dim=2, bin_no=10)
    # 10 bins, max_dist = 5 / 3
    _check_edges(bins, 10, 5.0 / 3.0)


def test_only_max_dist_given():
    bins = standard_bins(_points_2d(), dim=2, max_dist=8.0)
    # Sturges: 1 + log2(8) = 4 bins, cut off at 8
    _check_edges(bins, 4, 8.0)


def test_structured_mesh_uses_grid_points_and_axes():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 2.0, 3.0, 4.0])
    bins = standard_bins((x, y), dim=2, mesh_type="structured")
    # number of points 4 * 4 = 16, Sturges: 1 + log2(16) = 5 bins
    # box diameter sqrt(3**2 + 4**2) = 5, max_dist = 5 / 3
    _check_edges(bins, 5, 5.0 / 3.0)


def test_returns_double_precision_for_single_precision_input():
    x, y = _points_2d()
    bins = standard_bins((x.astype(np.float32), y.astype(np.float32)), dim=2)
    assert bins.dtype == np.float64


def test_latlon_default_bin_no_from_number_of_points():
    bins = standard_bins(_points_latlon(), latlon=True, max_dist=0.3)
    # Sturges: 1 + log2(8) = 4 bins, cut off at 0.3 rad
    _check_edges(bins, 4, 0.3)


@pytest.mark.parametrize(
    "scale, max_dist",
    [
        (RADIAN_SCALE, 0.5),  # radians
        (KM_SCALE, 1000.0),  # kilometres
        (DEGREE_SCALE, 30.0),  # degrees
    ],
)
def test_latlon_max_dist_is_in_bin_units(scale, max_dist):
    bins = standard_bins(
        _points_latlon(),
        latlon=True,
        bin_no=5,
        max_dist=max_dist,
        geo_scale=scale,
    )
    # 5 bins, last edge is the requested cut off in the chosen unit
    _check_edges(bins, 5, max_dist)


@pytest.mark.parametrize("scale", [KM_SCALE, DEGREE_SCALE])
def test_latlon_default_bins_scale_with_geo_scale(scale):
    radians = standard_bins(_points_latlon(), latlon=True)
    scaled = standard_bins(_points_latlon(), latlon=True, geo_scale=scale)
    # bins in another unit = bins in radians * units per radian
    np.testing.assert_allclose(scaled, radians * scale)


def test_latlon_default_geo_scale_is_radians():
    default = standard_bins(_points_latlon(), latlon=True)
    radians = standard_bins(
        _points_latlon(), latlon=True, geo_scale=RADIAN_SCALE
    )
    np.testing.assert_allclose(default, radians)


# LOOKS WRONG: "Bin edges need to be given in radians" for latlon, I would expect "in the unit set by geo_scale", since geo_scale allows km or degrees and this function returns the edges rather than receiving them.
# LOOKS WRONG: a ValueError "if a direction was specified" is described, I would expect no such statement here, since the signature has no direction argument.
# NOT SETTLED: the placement of the edges is not stated; should the first edge be 0 and should all bins have equal width?
# NOT SETTLED: the default max_dist for latlon has no stated distance measure; is the box diameter a great-circle arc or a chord, and between which corners?
