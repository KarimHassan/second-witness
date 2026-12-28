import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS

from photutils.detection.peakfinder import find_peaks


def make_image(pixels, shape=(11, 11), background=0.0):
    """Build an image from a {(x, y): value} mapping."""
    data = np.full(shape, background, dtype=float)
    for (x, y), value in pixels.items():
        data[y, x] = value
    return data


def peaks(table):
    """Return {(x, y): value} for the detected peaks."""
    if table is None:
        return {}
    result = {
        (int(x), int(y)): float(getattr(v, "value", v))
        for x, y, v in zip(table["x_peak"], table["y_peak"],
                           table["peak_value"])
    }
    # No pixel may be listed twice
    assert len(result) == len(table)
    return result


def com(data, mask=None):
    """Center of mass (x, y) of the unmasked, finite pixels."""
    weights = np.array(data, dtype=float)
    bad = ~np.isfinite(weights)
    if mask is not None:
        bad |= mask
    weights[bad] = 0.0
    yy, xx = np.indices(weights.shape)
    total = weights.sum()
    return (xx * weights).sum() / total, (yy * weights).sum() / total


def make_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [6.0, 6.0]
    wcs.wcs.cdelt = [-0.001, 0.001]
    return wcs


def brute_force_circle(data, radius, threshold):
    """Pixels above threshold that are the maximum within the radius."""
    yy, xx = np.indices(data.shape)
    expected = {}
    for y, x in np.ndindex(data.shape):
        inside = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        if data[y, x] > threshold and data[y, x] == data[inside].max():
            expected[(x, y)] = float(data[y, x])
    return expected


def test_single_peak_table_contents():
    data = make_image({(7, 3): 10.0})
    table = find_peaks(data, 1.0)
    assert isinstance(table, QTable)
    for name in ("id", "x_peak", "y_peak", "peak_value"):
        assert name in table.colnames
    for name in ("skycoord_peak", "x_centroid", "y_centroid",
                 "skycoord_centroid"):
        assert name not in table.colnames
    # One bright pixel at column x=7, row y=3
    assert peaks(table) == {(7, 3): 10.0}


def test_no_peaks_returns_none():
    data = make_image({(5, 5): 10.0})
    # 10 is not > 20
    assert find_peaks(data, 20.0) is None


def test_threshold_is_strict():
    data = make_image({(2, 2): 5.0, (8, 8): 6.0})
    # 5 > 5 is False; 6 > 5 is True
    assert peaks(find_peaks(data, 5.0)) == {(8, 8): 6.0}


def test_two_dimensional_threshold():
    data = make_image({(2, 2): 5.0, (8, 8): 6.0})
    threshold = np.ones(data.shape)
    threshold[8, 8] = 7.0
    # (2, 2): 5 > 1; (8, 8): 6 < 7
    assert peaks(find_peaks(data, threshold)) == {(2, 2): 5.0}


def test_default_box_suppresses_only_within_one_pixel():
    data = make_image({(3, 3): 10.0, (4, 4): 8.0, (7, 7): 10.0,
                       (9, 7): 8.0})
    # (4, 4) is inside the 3x3 box of (3, 3); (9, 7) is 2 pixels from (7, 7)
    assert peaks(find_peaks(data, 1.0)) == {(3, 3): 10.0, (7, 7): 10.0,
                                            (9, 7): 8.0}


def test_identical_adjacent_values_are_all_returned():
    data = make_image({(5, 5): 10.0, (6, 5): 10.0})
    assert peaks(find_peaks(data, 1.0)) == {(5, 5): 10.0, (6, 5): 10.0}


@pytest.mark.parametrize(
    ("box_size", "expected"),
    [
        # ny=1, nx=5: (7, 5) is suppressed, (5, 7) is not
        ((1, 5), {(5, 5): 10.0, (5, 7): 8.0}),
        # ny=5, nx=1: (5, 7) is suppressed, (7, 5) is not
        ((5, 1), {(5, 5): 10.0, (7, 5): 8.0}),
        # 5x5 suppresses both
        (5, {(5, 5): 10.0}),
    ],
)
def test_box_size_order(box_size, expected):
    data = make_image({(5, 5): 10.0, (7, 5): 8.0, (5, 7): 8.0})
    assert peaks(find_peaks(data, 1.0, box_size=box_size)) == expected


def test_footprint_overrides_box_size():
    data = make_image({(5, 5): 10.0, (7, 5): 8.0, (5, 7): 8.0})
    footprint = np.ones((1, 5), dtype=bool)
    table = find_peaks(data, 1.0, box_size=7, footprint=footprint)
    # Only the row neighbor (7, 5) is inside the 1x5 footprint
    assert peaks(table) == {(5, 5): 10.0, (5, 7): 8.0}


def test_non_rectangular_footprint():
    data = make_image({(5, 5): 10.0, (6, 6): 8.0})
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    # The diagonal neighbor is outside the cross
    assert peaks(find_peaks(data, 1.0, footprint=cross)) == {
        (5, 5): 10.0, (6, 6): 8.0}


def test_box_size_matches_brute_force():
    data = np.random.default_rng(1).uniform(1.0, 2.0, (25, 30))
    expected = {}
    for y, x in np.ndindex(data.shape):
        region = data[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
        # Strictly above threshold 1.5 and the maximum of the 5x5 region
        if data[y, x] > 1.5 and data[y, x] == region.max():
            expected[(x, y)] = float(data[y, x])
    assert peaks(find_peaks(data, 1.5, box_size=5)) == expected


def test_neither_box_size_nor_footprint_raises():
    with pytest.raises((ValueError, TypeError)):
        find_peaks(make_image({(5, 5): 10.0}), 1.0, box_size=None)


def test_masked_pixel_is_not_detected_and_does_not_suppress():
    data = make_image({(5, 5): 10.0, (6, 5): 100.0})
    mask = np.zeros(data.shape, dtype=bool)
    mask[5, 6] = True
    assert peaks(find_peaks(data, 1.0, mask=mask)) == {(5, 5): 10.0}


def test_masked_array_mask_is_combined_with_input_mask():
    data = make_image({(2, 2): 10.0, (5, 5): 20.0, (8, 8): 30.0})
    data_mask = np.zeros(data.shape, dtype=bool)
    data_mask[5, 5] = True
    mask = np.zeros(data.shape, dtype=bool)
    mask[8, 8] = True
    table = find_peaks(np.ma.MaskedArray(data, mask=data_mask), 1.0,
                       mask=mask)
    # (5, 5) and (8, 8) are each masked by one of the two masks
    assert peaks(table) == {(2, 2): 10.0}


def test_astropy_masked_array():
    data = make_image({(2, 2): 10.0, (8, 8): 30.0})
    data_mask = np.zeros(data.shape, dtype=bool)
    data_mask[8, 8] = True
    table = find_peaks(Masked(data, mask=data_mask), 1.0)
    assert peaks(table) == {(2, 2): 10.0}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_warn_and_are_masked(bad):
    data = make_image({(5, 5): 10.0, (6, 5): bad})
    original = data.copy()
    with pytest.warns(AstropyUserWarning):
        table = find_peaks(data, 1.0)
    assert peaks(table) == {(5, 5): 10.0}
    np.testing.assert_array_equal(data, original)


def test_already_masked_nonfinite_does_not_warn():
    data = make_image({(5, 5): 10.0, (6, 5): np.inf})
    mask = ~np.isfinite(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AstropyUserWarning)
        table = find_peaks(data, 1.0, mask=mask)
    assert peaks(table) == {(5, 5): 10.0}


def test_interior_peak_in_negative_image():
    data = make_image({(5, 5): -2.0}, background=-10.0)
    # -2 > -5, while the background -10 is not
    assert peaks(find_peaks(data, -5.0)) == {(5, 5): -2.0}


@pytest.mark.parametrize(
    ("border", "expected"),
    [
        (None, {(1, 5), (5, 1), (2, 2), (9, 5), (5, 9), (8, 8)}),
        # Excludes indices 0, 1, 9, 10 on both axes
        (2, {(2, 2), (8, 8)}),
        # (ny, nx) = (2, 0): excludes only rows 0, 1, 9, 10
        ((2, 0), {(1, 5), (2, 2), (9, 5), (8, 8)}),
        # (ny, nx) = (0, 2): excludes only columns 0, 1, 9, 10
        ((0, 2), {(5, 1), (2, 2), (5, 9), (8, 8)}),
    ],
)
def test_border(border, expected):
    data = make_image({pos: 10.0 for pos in
                       [(1, 5), (5, 1), (2, 2), (9, 5), (5, 9), (8, 8)]})
    assert set(peaks(find_peaks(data, 1.0, border=border))) == expected


def test_negative_border_raises():
    with pytest.raises((ValueError, TypeError)):
        find_peaks(make_image({(5, 5): 10.0}), 1.0, border=-1)


@pytest.mark.parametrize("min_separation", [None, 2.0])
def test_n_peaks_keeps_highest(min_separation):
    data = make_image({(1, 1): 5.0, (5, 5): 20.0, (9, 9): 10.0})
    table = find_peaks(data, 1.0, n_peaks=2, min_separation=min_separation)
    # The two largest of 5, 20, 10
    assert peaks(table) == {(5, 5): 20.0, (9, 9): 10.0}


def test_n_peaks_larger_than_number_found():
    data = make_image({(1, 1): 5.0, (5, 5): 20.0})
    assert peaks(find_peaks(data, 1.0, n_peaks=10)) == {
        (1, 1): 5.0, (5, 5): 20.0}


@pytest.mark.parametrize("n_peaks", [0, -1, 1.5])
def test_invalid_n_peaks_raises(n_peaks):
    with pytest.raises((ValueError, TypeError)):
        find_peaks(make_image({(5, 5): 10.0}), 1.0, n_peaks=n_peaks)


@pytest.mark.parametrize("radius", [2.0, 3.5, 4.0, 5.0, 6.3])
def test_min_separation_matches_brute_force(radius):
    data = np.random.default_rng(2).uniform(1.0, 2.0, (35, 40))
    table = find_peaks(data, 1.2, min_separation=radius)
    assert peaks(table) == brute_force_circle(data, radius, 1.2)


def test_min_separation_region_is_circular():
    data = make_image({(3, 3): 10.0, (6, 6): 8.0})
    # Distance sqrt(3**2 + 3**2) = 4.243 > 4
    assert peaks(find_peaks(data, 1.0, min_separation=4)) == {
        (3, 3): 10.0, (6, 6): 8.0}


def test_min_separation_exact_distance_is_too_close():
    data = make_image({(3, 5): 10.0, (6, 5): 8.0})
    # Distance 3 is not more than 3
    assert peaks(find_peaks(data, 1.0, min_separation=3)) == {(3, 5): 10.0}


def test_min_separation_ignores_box_size_and_footprint():
    data = make_image({(3, 5): 10.0, (7, 5): 8.0})
    # Distance 4 > 2, although an 11x11 region would contain both
    table = find_peaks(data, 1.0, min_separation=2, box_size=11,
                       footprint=np.ones((11, 11), dtype=bool))
    assert peaks(table) == {(3, 5): 10.0, (7, 5): 8.0}


@pytest.mark.parametrize("min_separation", [None, 0])
def test_min_separation_none_or_zero_keeps_ties(min_separation):
    data = make_image({(5, 5): 10.0, (6, 5): 10.0})
    table = find_peaks(data, 1.0, min_separation=min_separation)
    assert peaks(table) == {(5, 5): 10.0, (6, 5): 10.0}


def test_min_separation_below_one_returns_every_pixel():
    data = make_image({(5, 5): 10.0, (6, 5): 8.0, (7, 5): 6.0})
    # A radius of 0.5 contains only the central pixel
    assert peaks(find_peaks(data, 1.0, min_separation=0.5)) == {
        (5, 5): 10.0, (6, 5): 8.0, (7, 5): 6.0}


def test_plateau_gives_central_pixel():
    data = np.zeros((11, 11))
    data[4:7, 3:6] = 10.0
    # Mean x = (3 + 4 + 5) / 3 = 4; mean y = (4 + 5 + 6) / 3 = 5
    assert peaks(find_peaks(data, 1.0, min_separation=2)) == {(4, 5): 10.0}


def test_plateau_larger_than_min_separation_gives_one_peak():
    data = np.zeros((11, 15))
    data[5, 3:12] = 10.0
    # Mean x = (3 + 11) / 2 = 7
    assert peaks(find_peaks(data, 1.0, min_separation=1)) == {(7, 5): 10.0}


@pytest.mark.parametrize(
    ("min_separation", "number"),
    [
        (1.0, 2),  # sqrt(2) = 1.414 > 1: separate
        (1.5, 1),  # 1.414 <= 1.5: connected
    ],
)
def test_diagonal_tied_pixels(min_separation, number):
    data = make_image({(5, 5): 10.0, (6, 6): 10.0})
    table = find_peaks(data, 1.0, min_separation=min_separation)
    assert len(peaks(table)) == number
    assert set(peaks(table)) <= {(5, 5), (6, 6)}


def test_equal_single_pixels_keep_first_in_row_major_order():
    data = make_image({(6, 3): 10.0, (3, 4): 10.0})
    # Distance sqrt(9 + 1) = 3.16 <= 4; y=3 comes before y=4
    assert peaks(find_peaks(data, 1.0, min_separation=4)) == {(6, 3): 10.0}


def test_larger_plateau_is_preferred_over_isolated_pixel():
    data = make_image({(2, 5): 10.0, (5, 5): 10.0, (6, 5): 10.0,
                       (7, 5): 10.0})
    # Plateau peak x = (5 + 6 + 7) / 3 = 6; distance to (2, 5) is 4 <= 4
    assert peaks(find_peaks(data, 1.0, min_separation=4)) == {(6, 5): 10.0}


@pytest.mark.parametrize(
    ("box_size", "x_expected"),
    [
        # (7, 4) is outside the 3x3 box
        (3, 5.0),
        # (5*10 + 7*5) / 15 = 85 / 15
        (5, 85 / 15),
    ],
)
def test_centroid_uses_box_size(box_size, x_expected):
    data = make_image({(5, 4): 10.0, (7, 4): 5.0})
    table = find_peaks(data, 7.0, box_size=box_size, centroid_func=com)
    assert peaks(table) == {(5, 4): 10.0}
    assert table["x_centroid"][0] == pytest.approx(x_expected)
    assert table["y_centroid"][0] == pytest.approx(4.0)


def test_centroid_region_not_set_by_min_separation():
    data = make_image({(5, 4): 10.0, (6, 4): 5.0, (7, 4): 5.0})
    table = find_peaks(data, 1.0, min_separation=4, centroid_func=com)
    # Default 3x3 region: (5*10 + 6*5) / 15 = 80 / 15
    assert table["x_centroid"][0] == pytest.approx(80 / 15)
    assert table["y_centroid"][0] == pytest.approx(4.0)


def test_centroid_uses_footprint():
    data = make_image({(5, 5): 10.0, (6, 5): 5.0, (6, 6): 5.0})
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    table = find_peaks(data, 7.0, footprint=cross, centroid_func=com)
    # (6, 6) is outside the cross: x = (5*10 + 6*5) / 15 = 80 / 15
    assert table["x_centroid"][0] == pytest.approx(80 / 15)
    assert table["y_centroid"][0] == pytest.approx(5.0)


def test_error_is_passed_to_centroid_func():
    data = make_image({(5, 4): 10.0})
    error = np.arange(121, dtype=float).reshape(11, 11)
    received = []

    def centroid(cutout, mask=None, error=None):
        received.append(np.array(error))
        return com(cutout, mask=mask)

    find_peaks(data, 1.0, centroid_func=centroid, error=error)
    # 3x3 region centered on x=5, y=4: rows 3..5, columns 4..6
    assert any(np.array_equal(item, error[3:6, 4:7]) for item in received)


def test_error_ignored_if_centroid_func_does_not_accept_it():
    data = make_image({(5, 4): 10.0})
    table = find_peaks(data, 1.0, centroid_func=com,
                       error=np.ones(data.shape))
    assert table["x_centroid"][0] == pytest.approx(5.0)
    assert table["y_centroid"][0] == pytest.approx(4.0)


def test_even_box_size_with_centroid_func_raises():
    with pytest.raises(ValueError):
        find_peaks(make_image({(5, 5): 10.0}), 1.0, box_size=4,
                   centroid_func=com)


def test_wcs_without_centroid():
    wcs = make_wcs()
    table = find_peaks(make_image({(7, 3): 10.0}), 1.0, wcs=wcs)
    assert "skycoord_peak" in table.colnames
    assert "skycoord_centroid" not in table.colnames
    expected = wcs.pixel_to_world(7, 3)
    assert table["skycoord_peak"][0].separation(expected).arcsec < 1e-6


def test_wcs_with_centroid():
    wcs = make_wcs()
    data = make_image({(7, 3): 10.0, (8, 3): 5.0})
    table = find_peaks(data, 1.0, wcs=wcs, centroid_func=com)
    # x = (7*10 + 8*5) / 15 = 110 / 15
    expected = wcs.pixel_to_world(110 / 15, 3)
    assert table["skycoord_centroid"][0].separation(expected).arcsec < 1e-6
    expected_peak = wcs.pixel_to_world(7, 3)
    assert table["skycoord_peak"][0].separation(expected_peak).arcsec < 1e-6


def test_quantity_data():
    data = make_image({(7, 3): 10.0}) * u.Jy
    table = find_peaks(data, 1.0 * u.Jy)
    assert table["peak_value"].unit == u.Jy
    assert peaks(table) == {(7, 3): 10.0}


def test_quantity_data_with_unitless_threshold_raises():
    data = make_image({(7, 3): 10.0}) * u.Jy
    with pytest.raises((ValueError, TypeError, u.UnitsError)):
        find_peaks(data, 1.0)


# LOOKS WRONG: pixels outside the image are treated as zero, so edge peaks in all-negative images may be suppressed; I would expect outside pixels to be ignored, because a peak is defined as a maximum above the threshold within the local region of the image.

# NOT SETTLED: when equal-valued peaks tie for the last place allowed by n_peaks, which of them should be returned?
# NOT SETTLED: for an even box_size or footprint dimension, toward which side of the pixel does the local region extend?
