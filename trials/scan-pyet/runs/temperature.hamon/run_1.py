import numpy as np
import pandas as pd
import pytest

from pyet.temperature import hamon

# At lat = 0 the sunset hour angle is pi/2 for any declination, so DL = 12 h
# and DL/12 = 1. This gives exact expected values without choosing a
# solar declination formula.
EQUATOR = 0.0
LAT_50N = 0.8727  # 50 degrees in radians


def series(values, start="2001-06-21"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_method0_values_at_equator():
    result = hamon(series([-10, 0, 10, 20]), EQUATOR)
    expected = [
        0.535261,  # 1 * 1^2 * exp(-10/16)
        1.0,       # 1 * 1^2 * exp(0)
        1.868246,  # 1 * 1^2 * exp(10/16)
        3.490343,  # 1 * 1^2 * exp(20/16)
    ]
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


def test_method0_returns_series_with_input_index():
    tmean = series([5, 10, 15])
    result = hamon(tmean, LAT_50N)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_default_method_is_zero():
    tmean = series([5, 15, 25])
    np.testing.assert_allclose(
        np.asarray(hamon(tmean, LAT_50N)),
        np.asarray(hamon(tmean, LAT_50N, method=0)),
    )


def test_method0_k_scales_result():
    result = hamon(series([20]), EQUATOR, k=1.5)
    # 1.5 * exp(20/16) = 1.5 * 3.490343 = 5.235515
    assert result.iloc[0] == pytest.approx(5.235515, rel=1e-5)


def test_method0_midsummer_at_50_north():
    result = hamon(series([20], "2001-06-21"), LAT_50N)
    # FAO-56: J = 172, declination = 0.409 rad,
    # ws = arccos(-tan(50 deg) * tan(0.409)) = 121.1 deg, DL = 16.15 h
    # (16.15/12)^2 * exp(20/16) = 1.8113 * 3.490343 = 6.322
    # 4 % tolerance allows for other accepted day-length formulas
    assert result.iloc[0] == pytest.approx(6.322, rel=0.04)


def test_method0_summer_exceeds_winter_in_north():
    summer = hamon(series([10], "2001-06-21"), LAT_50N).iloc[0]
    winter = hamon(series([10], "2001-12-21"), LAT_50N).iloc[0]
    # DL > 12 h in June and DL < 12 h in December; exp(10/16) = 1.868246
    assert summer > 1.868246 > winter


def test_method0_seasons_reverse_in_south():
    june = hamon(series([10], "2001-06-21"), -LAT_50N).iloc[0]
    december = hamon(series([10], "2001-12-21"), -LAT_50N).iloc[0]
    # southern winter in June, southern summer in December
    assert december > 1.868246 > june


def test_method1_values_at_equator():
    result = hamon(series([0, 10, 20]), EQUATOR, method=1)
    # Hamon's pt = 4.95 * exp(0.062 T) / 100. The docstring prints /16,
    # which contradicts c = 13.97 = 0.55 in * 25.4 mm/in (see note below).
    expected = [
        0.691515,  # 13.97 * 4.95 * exp(0) / 100
        1.285477,  # 13.97 * 4.95 * exp(0.62) / 100
        2.389608,  # 13.97 * 4.95 * exp(1.24) / 100
    ]
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-4)


def test_method1_c_scales_result():
    result = hamon(series([20]), EQUATOR, method=1, c=27.94)
    # 2 * 2.389608 = 4.779216
    assert result.iloc[0] == pytest.approx(4.779216, rel=1e-4)


def test_method2_zero_degrees_at_equator():
    result = hamon(series([0]), EQUATOR, method=2)
    # 218.527 * 1 / 273.3 * exp(0) = 0.799586
    assert result.iloc[0] == pytest.approx(0.799586, rel=1e-3)


def test_method2_warm_values_at_equator():
    result = hamon(series([10, 20]), EQUATOR, method=2)
    # Saturation vapour pressure exponent is 17.27 T / (T + 237.3).
    # The docstring prints 273.3 in the exponent (see note below).
    expected = [
        1.550760,  # 218.527 / 283.3 * exp(172.7 / 247.3)
        2.852272,  # 218.527 / 293.3 * exp(345.4 / 257.3)
    ]
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-3)


def test_method2_cc_scales_result():
    result = hamon(series([0]), EQUATOR, method=2, cc=437.054)
    # 437.054 / 273.3 = 1.599173
    assert result.iloc[0] == pytest.approx(1.599173, rel=1e-3)


def test_method3_values_with_12_hours():
    result = hamon(series([0, 20]), EQUATOR, method=3, n=12)
    # es in kPa (FAO-56): es(0) = 0.6108, es(20) = 2.338282
    expected = [
        0.678026,  # 14 * 1 * (216.7 * 0.6108 * 10 / 273.3) / 100
        2.418643,  # 14 * 1 * (216.7 * 2.338282 * 10 / 293.3) / 100
    ]
    # 0.5 % tolerance covers 14 versus 13.97 (= 0.55 * 25.4)
    np.testing.assert_allclose(np.asarray(result), expected, rtol=5e-3)


def test_method3_depends_on_square_of_n():
    result = hamon(series([20]), EQUATOR, method=3, n=6)
    # 2.418643 * (6/12)^2 = 0.604661
    assert result.iloc[0] == pytest.approx(0.604661, rel=5e-3)


def test_clip_zero_replaces_negative_values():
    # a negative k is used only to force a negative raw value
    result = hamon(series([0]), EQUATOR, k=-1)
    assert result.iloc[0] == 0


def test_clip_zero_false_keeps_negative_values():
    result = hamon(series([0]), EQUATOR, k=-1, clip_zero=False)
    # -1 * 1^2 * exp(0) = -1
    assert result.iloc[0] == pytest.approx(-1.0)


# LOOKS WRONG: method 1 states pt = 4.95 exp(0.062 T)/16, I would expect /100, because Hamon's formula with c = 13.97 uses /100 and /16 gives about 14.9 mm/d at 20 °C and 12 h.
# LOOKS WRONG: method 2 states exp(17.27 T/(T + 273.3)), I would expect exp(17.27 T/(T + 237.3)), because this is the Tetens saturation vapour pressure term.
# LOOKS WRONG: n is described as actual sunshine duration, I would expect possible daylight hours for method 3, because Hamon's D is day length and not measured sunshine.

# NOT SETTLED: method 3 does not define es or the default for n; should es come from tmean or from tmax and tmin, and is n = None replaced by the computed day length?
# NOT SETTLED: DL has no stated formula; which day-length definition (for example FAO-56 equation 34) should be used away from the equator?
