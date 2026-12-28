import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS

from photutils.detection.peakfinder import find_peaks


def image(pixels, shape=(15, 15), background=0.0):
    """Make an image from a {(y, x): value} mapping."""
    data = np.full(shape, background, dtype=float)
    for (y, x), value in pixels.items():
        data[y, x] = value
    return data


def peaks(table):
    """Return the peaks as a sorted list of (y, x, value)."""
    if table is None:
        return []
    return sorted((int(y), int(x), float(v)) for x, y, v in
                  zip(table['x_peak'], table['y_peak'], table['peak_value']))


def test_single_peak_position_value_and_columns():
    table = find_peaks(image({(4, 9): 7.0}), 1.0)
    # row 4 is y=4, column 9 is x=9
    assert peaks(table) == [(4, 9, 7.0)]
    for name in ('id', 'x_peak', 'y_peak', 'peak_value'):
        assert name in table.colnames
    assert 'x_centroid' not in table.colnames
    assert 'skycoord_peak' not in table.colnames


def test_no_peaks_returns_none():
    # 3 is below the threshold of 10
    assert find_peaks(image({(5, 5): 3.0}), 10.0) is None


def test_threshold_is_strict():
    data = image({(3, 3): 5.0, (10, 10): 5.5})
    # 5.0 is not > 5.0, but 5.5 is
    assert peaks(find_peaks(data, 5.0)) == [(10, 10, 5.5)]


def test_pixelwise_threshold():
    data = image({(3, 3): 5.0, (10, 10): 5.0})
    threshold = np.ones(data.shape)
    threshold[3, 3] = 6.0  # 5 < 6, rejected; 5 > 1 at (10, 10)
    assert peaks(find_peaks(data, threshold)) == [(10, 10, 5.0)]


def test_default_box_size_is_3():
    data = image({(5, 5): 10.0, (5, 7): 8.0, (10, 5): 10.0, (10, 6): 8.0})
    # A 3x3 box reaches +/-1: (5, 7) is 2 away (kept),
    # (10, 6) is 1 away from a brighter pixel (rejected)
    assert peaks(find_peaks(data, 1.0)) == [
        (5, 5, 10.0), (5, 7, 8.0), (10, 5, 10.0)]


def test_larger_box_size():
    data = image({(5, 5): 10.0, (5, 7): 8.0})
    # A 5x5 box reaches +/-2, so 10 suppresses 8
    assert peaks(find_peaks(data, 1.0, box_size=5)) == [(5, 5, 10.0)]


def test_box_size_is_ny_nx():
    data = image({(5, 5): 10.0, (5, 8): 8.0, (8, 5): 9.0})
    # (ny, nx) = (1, 7): reaches 0 rows and +/-3 columns.
    # (5, 8) is suppressed; (8, 5) is in another row
    assert peaks(find_peaks(data, 1.0, box_size=(1, 7))) == [
        (5, 5, 10.0), (8, 5, 9.0)]


def test_footprint_overrides_box_size():
    data = image({(5, 5): 10.0, (5, 7): 8.0, (7, 5): 9.0})
    footprint = np.ones((1, 5), dtype=bool)  # +/-2 columns only
    table = find_peaks(data, 1.0, box_size=11, footprint=footprint)
    assert peaks(table) == [(5, 5, 10.0), (7, 5, 9.0)]


def test_identical_values_in_region_all_returned():
    data = image({(5, 5): 4.0, (5, 6): 4.0})
    assert peaks(find_peaks(data, 1.0)) == [(5, 5, 4.0), (5, 6, 4.0)]


def test_mask_excludes_and_does_not_suppress():
    data = image({(5, 5): 100.0, (5, 6): 8.0})
    mask = np.zeros(data.shape, dtype=bool)
    mask[5, 5] = True
    assert peaks(find_peaks(data, 1.0, mask=mask)) == [(5, 6, 8.0)]


@pytest.mark.parametrize('kind', ['numpy', 'astropy'])
def test_masked_input_is_combined_with_mask(kind):
    data = image({(3, 3): 9.0, (7, 7): 8.0, (11, 11): 7.0})
    own = np.zeros(data.shape, dtype=bool)
    own[3, 3] = True
    extra = np.zeros(data.shape, dtype=bool)
    extra[7, 7] = True
    if kind == 'numpy':
        masked = np.ma.MaskedArray(data, mask=own)
    else:
        masked = Masked(data, mask=own)
    # 9 and 8 are masked by one mask each, leaving 7
    assert peaks(find_peaks(masked, 1.0, mask=extra)) == [(11, 11, 7.0)]


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_unmasked_nonfinite_warns_and_is_excluded(bad):
    data = image({(5, 5): bad, (5, 6): 8.0})
    with pytest.warns(AstropyUserWarning):
        table = find_peaks(data, 1.0)
    assert peaks(table) == [(5, 6, 8.0)]


def test_masked_nonfinite_does_not_warn():
    data = image({(5, 5): np.nan, (5, 6): 8.0})
    mask = np.isnan(data)
    with warnings.catch_warnings():
        warnings.simplefilter('error', AstropyUserWarning)
        table = find_peaks(data, 1.0, mask=mask)
    assert peaks(table) == [(5, 6, 8.0)]


def test_scalar_border():
    data = image({(1, 7): 5.0, (7, 13): 5.0, (2, 2): 5.0, (12, 12): 5.0})
    # border=2 in a 15x15 image keeps indices 2..12
    assert peaks(find_peaks(data, 1.0, border=2)) == [
        (2, 2, 5.0), (12, 12, 5.0)]


def test_border_is_ny_nx():
    data = image({(1, 7): 5.0, (7, 1): 6.0, (7, 7): 7.0})
    # (ny, nx) = (3, 0): rows 3..11 and all columns
    assert peaks(find_peaks(data, 1.0, border=(3, 0))) == [
        (7, 1, 6.0), (7, 7, 7.0)]


def test_negative_border_raises():
    with pytest.raises(Exception):
        find_peaks(image({(5, 5): 5.0}), 1.0, border=-1)


def test_n_peaks_keeps_brightest():
    data = image({(2, 2): 3.0, (2, 10): 9.0, (10, 2): 5.0, (10, 10): 7.0})
    # the two largest of {3, 9, 5, 7} are 9 and 7
    assert peaks(find_peaks(data, 1.0, n_peaks=2)) == [
        (2, 10, 9.0), (10, 10, 7.0)]


@pytest.mark.parametrize('second', [8.0, 10.0])
def test_min_separation_exact_distance_is_too_close(second):
    data = image({(5, 5): 10.0, (5, 8): second})
    # distance = 3 = min_separation; the brighter or, if tied,
    # first in row-major order is (5, 5)
    assert peaks(find_peaks(data, 1.0, min_separation=3)) == [(5, 5, 10.0)]


def test_min_separation_region_is_circular():
    data = image({(5, 5): 10.0, (8, 8): 8.0})
    # distance = sqrt(3**2 + 3**2) = 4.24 > 4
    assert peaks(find_peaks(data, 1.0, min_separation=4)) == [
        (5, 5, 10.0), (8, 8, 8.0)]


def test_min_separation_large_radius():
    data = image({(10, 10): 10.0, (10, 16): 8.0, (16, 16): 7.0},
                 shape=(30, 30))
    # (10, 16) is 6 <= 6 from the 10, rejected.
    # (16, 16) is 6 <= 6 from the 8 (a brighter pixel in its circle),
    # so it is not a local maximum
    assert peaks(find_peaks(data, 1.0, min_separation=6)) == [(10, 10, 10.0)]


def test_min_separation_ignores_box_size():
    data = image({(5, 3): 10.0, (5, 8): 8.0})
    # distance 5 > 2; box_size=11 is not used for detection
    table = find_peaks(data, 1.0, box_size=11, min_separation=2)
    assert peaks(table) == [(5, 3, 10.0), (5, 8, 8.0)]


def test_min_separation_zero_uses_box_size():
    data = image({(5, 5): 10.0, (5, 7): 8.0})
    table = find_peaks(data, 1.0, box_size=5, min_separation=0)
    assert peaks(table) == [(5, 5, 10.0)]


def test_plateau_larger_than_min_separation_gives_one_peak():
    data = image({(5, x): 6.0 for x in range(2, 9)})
    # centroid x = (2+3+4+5+6+7+8)/7 = 5
    assert peaks(find_peaks(data, 1.0, min_separation=2)) == [(5, 5, 6.0)]


def test_diagonal_pixels_not_connected_below_sqrt2():
    data = image({(5, 5): 6.0, (6, 6): 6.0})
    # distance sqrt(2) = 1.414 > 1
    assert peaks(find_peaks(data, 1.0, min_separation=1)) == [
        (5, 5, 6.0), (6, 6, 6.0)]


def test_min_separation_below_one_returns_every_pixel():
    data = image({(5, 5): 9.0, (5, 6): 6.0, (5, 7): 6.0})
    assert peaks(find_peaks(data, 1.0, min_separation=0.5)) == [
        (5, 5, 9.0), (5, 6, 6.0), (5, 7, 6.0)]


def test_larger_plateau_preferred_over_earlier_single_pixel():
    pixels = {(y, x): 6.0 for y in range(6, 9) for x in range(6, 9)}
    pixels[(3, 7)] = 6.0
    # plateau center (7, 7) is 4 <= 4 from (3, 7); 9 pixels beat 1
    table = find_peaks(image(pixels), 1.0, min_separation=4)
    assert peaks(table) == [(7, 7, 6.0)]


def test_negative_data_interior_peak():
    data = image({(7, 7): -1.0}, background=-10.0)
    assert peaks(find_peaks(data, -5.0)) == [(7, 7, -1.0)]


def test_quantity_input():
    data = image({(5, 5): 5.0}) * u.Jy
    table = find_peaks(data, 1.0 * u.Jy)
    assert table['peak_value'][0] == 5.0 * u.Jy


def test_quantity_data_with_unitless_threshold_raises():
    with pytest.raises(Exception):
        find_peaks(image({(5, 5): 5.0}) * u.Jy, 1.0)


def test_centroid_func_region_coordinates_and_error():
    data = image({(6, 9): 5.0})
    error = np.arange(data.size, dtype=float).reshape(data.shape)
    seen = []

    def centroid(cutout, mask=None, error=None):
        seen.append((np.array(cutout), np.array(error)))
        # offset (+0.25, -0.25) from the cutout center
        ny, nx = cutout.shape
        return (nx - 1) / 2 + 0.25, (ny - 1) / 2 - 0.25

    table = find_peaks(data, 1.0, box_size=(3, 5), centroid_func=centroid,
                       error=error)
    # x = 9 + 0.25, y = 6 - 0.25
    assert table['x_centroid'][0] == pytest.approx(9.25)
    assert table['y_centroid'][0] == pytest.approx(5.75)
    # rows 6 +/- 1, columns 9 +/- 2
    np.testing.assert_array_equal(seen[-1][0], data[5:8, 7:12])
    np.testing.assert_array_equal(seen[-1][1], error[5:8, 7:12])


def test_centroid_func_without_error_keyword():
    def centroid(cutout, mask=None):
        return 1.0, 1.0  # center of a 3x3 cutout

    data = image({(6, 9): 5.0})
    table = find_peaks(data, 1.0, centroid_func=centroid,
                       error=np.ones(data.shape))
    assert table['x_centroid'][0] == pytest.approx(9.0)
    assert table['y_centroid'][0] == pytest.approx(6.0)


@pytest.mark.parametrize('use_footprint', [False, True])
def test_centroid_region_with_min_separation(use_footprint):
    shapes = []

    def centroid(cutout, mask=None):
        shapes.append(cutout.shape)
        ny, nx = cutout.shape
        return (nx - 1) / 2, (ny - 1) / 2

    footprint = np.ones((5, 7), dtype=bool) if use_footprint else None
    find_peaks(image({(7, 7): 5.0}), 1.0, min_separation=4,
               footprint=footprint, centroid_func=centroid)
    # footprint if given, else the default box_size of 3
    assert shapes[-1] == ((5, 7) if use_footprint else (3, 3))


def test_centroid_func_requires_odd_box_size():
    def centroid(cutout, mask=None):
        return 0.0, 0.0

    with pytest.raises(Exception):
        find_peaks(image({(5, 5): 5.0}), 1.0, box_size=4,
                   centroid_func=centroid)


def test_wcs_sky_coordinates():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [8.0, 8.0]
    wcs.wcs.cdelt = [-0.001, 0.001]

    def centroid(cutout, mask=None):
        return 1.25, 1.0  # +0.25 in x from the 3x3 center

    table = find_peaks(image({(4, 9): 5.0}), 1.0, wcs=wcs,
                       centroid_func=centroid)
    # peak (x, y) = (9, 4); centroid (9 + 0.25, 4)
    for name, x in (('skycoord_peak', 9.0), ('skycoord_centroid', 9.25)):
        expected = wcs.pixel_to_world(x, 4.0)
        assert table[name][0].separation(expected).arcsec < 1e-6


# NOT SETTLED: a plateau such as a 2x2 saturated core has several pixels equally near its centroid; which of them should be returned as the peak?
# NOT SETTLED: when equal-valued peaks straddle the n_peaks cutoff, which of them should be kept?
