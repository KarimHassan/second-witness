import numpy as np
import pandas as pd
import pytest

from pyet.temperature import hamon

# At the equator the daylight length DL is 12 h on every day, so DL/12 = 1.
EQUATOR = 0.0


def series(values, start="2021-03-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected, rel=1e-3):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rel=rel)


def test_method0_equator_values():
    tmean = series([-5.0, 0.0, 10.0, 20.0])
    expected = [
        0.731616,  # exp(-5/16) = exp(-0.3125)
        1.0,  # exp(0/16)
        1.868246,  # exp(10/16) = exp(0.625)
        3.490343,  # exp(20/16) = exp(1.25)
    ]
    check(hamon(tmean, EQUATOR, method=0), expected)


def test_method0_is_default():
    tmean = series([20.0])
    # exp(20/16) = 3.490343
    check(hamon(tmean, EQUATOR), [3.490343])


def test_method0_calibration_coefficient():
    tmean = series([20.0])
    # 1.2 * exp(1.25) = 1.2 * 3.490343 = 4.188412
    check(hamon(tmean, EQUATOR, k=1.2, method=0), [4.188412])


def test_method1_equator_values():
    # Hamon (1963): 0.55 in * 25.4 = 13.97 mm, with Pt / 100 (not / 16 as printed).
    tmean = series([0.0, 10.0, 20.0])
    expected = [
        0.691515,  # 13.97 * 4.95 * exp(0) / 100
        1.285477,  # 13.97 * 4.95 * 1.858928 / 100
        2.389610,  # 13.97 * 4.95 * 3.455613 / 100
    ]
    check(hamon(tmean, EQUATOR, method=1), expected)


def test_method1_constant_scales_result():
    tmean = series([20.0])
    base = hamon(tmean, EQUATOR, method=1, c=13.97)
    doubled = hamon(tmean, EQUATOR, method=1, c=27.94)
    # PET is linear in c: 27.94 / 13.97 = 2
    check(doubled, 2 * np.asarray(base))


def test_method2_equator_values():
    # Saturation vapour pressure exponent uses T + 237.3 (Tetens).
    tmean = series([0.0, 10.0, 20.0])
    expected = [
        0.799587,  # 218.527 / 273.3 * exp(0)
        1.550759,  # 218.527 / 283.3 * exp(172.7 / 247.3 = 0.698342) = 0.771362 * 2.010416
        2.852272,  # 218.527 / 293.3 * exp(345.4 / 257.3 = 1.342402) = 0.745063 * 3.828229
    ]
    check(hamon(tmean, EQUATOR, method=2), expected)


def test_method2_coefficient_scales_result():
    tmean = series([15.0])
    base = hamon(tmean, EQUATOR, method=2, cc=218.527)
    doubled = hamon(tmean, EQUATOR, method=2, cc=437.054)
    # PET is linear in cc: 437.054 / 218.527 = 2
    check(doubled, 2 * np.asarray(base))


def test_method3_equator_values():
    # n = 12 h equals the equatorial day length, so (n/12)^2 = 1.
    # e_s [kPa] = 0.6108 * exp(17.27 T / (T + 237.3))
    tmean = series([10.0, 20.0])
    expected = [
        1.314999,  # 14 * (216.7 * 1.227962 * 10 / 283.3 = 9.39285) / 100
        2.418643,  # 14 * (216.7 * 2.338282 * 10 / 293.3 = 17.27602) / 100
    ]
    check(hamon(tmean, EQUATOR, n=12.0, method=3), expected)


@pytest.mark.parametrize("method", [0, 1, 2])
def test_returns_series_with_same_index(method):
    tmean = series([5.0, 10.0, 15.0])
    result = hamon(tmean, 0.8, method=method)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


@pytest.mark.parametrize("method", [0, 1, 2])
def test_clip_zero_leaves_positive_values_unchanged(method):
    tmean = series([-10.0, 0.0, 25.0])
    clipped = hamon(tmean, 0.8, method=method, clip_zero=True)
    unclipped = hamon(tmean, 0.8, method=method, clip_zero=False)
    # every term of the equation is positive here, so nothing is clipped
    assert np.all(np.asarray(unclipped) > 0)
    check(clipped, np.asarray(unclipped))


def test_method0_midsummer_at_50_degrees_north():
    tmean = series([16.0], start="2021-06-21")
    # DL is about 16.15 h: (16.15 / 12)^2 * exp(1) = 1.8113 * 2.71828 = 4.924
    # 3 % tolerance covers differences between day length approximations
    check(hamon(tmean, np.deg2rad(50.0), method=0), [4.924], rel=0.03)


@pytest.mark.parametrize("method", [0, 1, 2])
def test_hemispheres_have_opposite_seasons(method):
    june = series([15.0], start="2021-06-21")
    december = series([15.0], start="2021-12-21")
    lat = np.deg2rad(50.0)
    # longer days give more PET at the same temperature
    assert hamon(june, lat, method=method).iloc[0] > hamon(december, lat, method=method).iloc[0]
    assert hamon(june, -lat, method=method).iloc[0] < hamon(december, -lat, method=method).iloc[0]


# LOOKS WRONG: method 1 states pt = 4.95 exp(0.062 T) / 16, I would expect / 100, because Hamon's equation with c = 13.97 = 0.55 * 25.4 uses Pt / 100 and / 16 gives values 6.25 times larger.
# LOOKS WRONG: method 2 states exp(17.27 T / (T + 273.3)), I would expect T + 237.3 in the exponent (273.3 only in the prefactor), as in the Tetens saturation vapour pressure equation.
# LOOKS WRONG: n is described as actual duration of sunshine, I would expect possible daylight hours, because Hamon's method uses day length regardless of cloud cover.

# NOT SETTLED: DL has no stated formula; which day length equation (for example FAO-56 eq. 34 or another astronomical approximation) should be used away from the equator?
# NOT SETTLED: e_s is undefined for method 3; when tmax and tmin are given, should it come from tmean or be the average of e_s(tmax) and e_s(tmin)?
