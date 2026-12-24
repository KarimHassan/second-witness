import numpy as np
import pandas as pd
import pytest

from pyet.temperature import hamon


def series(values, start="2021-06-21"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


# At lat = 0 the astronomical day length is 12 h every day, so DL / 12 = 1.


def test_method0_equator_values():
    tmean = series([-5.0, 0.0, 10.0, 20.0, 30.0])
    result = hamon(tmean, 0.0, method=0)
    expected = [
        0.731616,  # exp(-5 / 16) = exp(-0.3125)
        1.000000,  # exp(0)
        1.868246,  # exp(10 / 16) = exp(0.625)
        3.490343,  # exp(20 / 16) = exp(1.25)
        6.520819,  # exp(30 / 16) = exp(1.875)
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-5)


def test_default_method_is_method0():
    result = hamon(series([20.0]), 0.0)
    # exp(20 / 16) = 3.490343
    assert result.iloc[0] == pytest.approx(3.490343, rel=1e-5)


def test_method0_calibration_coefficient():
    result = hamon(series([20.0]), 0.0, k=1.2)
    # 1.2 * 3.490343 = 4.188412
    assert result.iloc[0] == pytest.approx(4.188412, rel=1e-5)


def test_method1_equator_values():
    result = hamon(series([10.0, 20.0]), 0.0, method=1)
    # Hamon: 0.55 in * 25.4 = 13.97 mm, times saturated vapour density / 100,
    # with density pt = 4.95 * exp(0.062 T) g m-3 (the docstring's "/ 16" is
    # inconsistent with this, see note at the end of the file)
    expected = [
        1.285477,  # 13.97 * 4.95 * exp(0.62) / 100 = 13.97 * 9.201694 / 100
        2.389609,  # 13.97 * 4.95 * exp(1.24) / 100 = 13.97 * 17.105285 / 100
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-4)


def test_method1_coefficient_c_scales_result():
    tmean = series([5.0, 15.0, 25.0])
    base = hamon(tmean, 0.0, method=1)
    doubled = hamon(tmean, 0.0, method=1, c=27.94)  # 2 * 13.97
    np.testing.assert_allclose(doubled.to_numpy(), 2 * base.to_numpy(), rtol=1e-10)


def test_method2_equator_values():
    result = hamon(series([0.0, 10.0, 20.0]), 0.0, method=2)
    # Tetens exponent uses T + 237.3; the vapour density term uses T + 273.3
    expected = [
        0.799587,  # 218.527 / 273.3 * exp(0)
        1.550760,  # 218.527 / 283.3 * exp(172.7 / 247.3) = 0.771362 * 2.010418
        2.852272,  # 218.527 / 293.3 * exp(345.4 / 257.3) = 0.745063 * 3.828228
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-4)


def test_method2_coefficient_cc_scales_result():
    tmean = series([5.0, 15.0, 25.0])
    base = hamon(tmean, 0.0, method=2)
    doubled = hamon(tmean, 0.0, method=2, cc=437.054)  # 2 * 218.527
    np.testing.assert_allclose(doubled.to_numpy(), 2 * base.to_numpy(), rtol=1e-10)


def test_method3_with_twelve_hours():
    result = hamon(series([20.0]), 0.0, n=12.0, method=3)
    # es = 0.6108 * exp(17.27 * 20 / 257.3) = 2.338282 kPa
    # density = 216.7 * 23.38282 / 293.3 = 17.27602 g m-3
    # PET = 14 * 1**2 * 17.27602 / 100 = 2.418643
    assert result.iloc[0] == pytest.approx(2.418643, rel=2e-3)


def test_method3_uses_square_of_n_over_12():
    n = series([6.0, 9.0])
    result = hamon(series([20.0, 20.0]), 0.0, n=n, method=3)
    expected = [
        0.604661,  # 2.418643 * (6 / 12)**2
        1.360487,  # 2.418643 * (9 / 12)**2
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-3)


def test_method0_midlatitude_summer_day():
    result = hamon(series([20.0]), np.pi / 4, method=0)
    # 21 June (J = 172), FAO-56: declination = 0.409 rad,
    # ws = arccos(-tan(45 deg) * tan(0.409)) = 2.01914, DL = 24 / pi * ws = 15.425 h
    # PET = (15.425 / 12)**2 * 3.490343 = 5.767
    # 5 % tolerance allows for other day length formulations
    assert result.iloc[0] == pytest.approx(5.767, rel=0.05)


@pytest.mark.parametrize("start", ["2021-01-15", "2021-06-21", "2021-10-01"])
def test_day_length_exponents_agree_between_methods(start):
    tmean = series([12.0], start)
    lat = 0.9
    ratio = {
        m: hamon(tmean, lat, method=m).iloc[0] / hamon(tmean, 0.0, method=m).iloc[0]
        for m in (0, 1, 2)
    }
    # methods 0 and 1 use (DL / 12)**2, method 2 uses DL / 12
    assert ratio[0] == pytest.approx(ratio[2] ** 2, rel=1e-8)
    assert ratio[1] == pytest.approx(ratio[0], rel=1e-8)


def test_northern_hemisphere_seasonality():
    summer = hamon(series([15.0], "2021-06-21"), 0.8).iloc[0]
    winter = hamon(series([15.0], "2021-12-21"), 0.8).iloc[0]
    equator = np.exp(15.0 / 16)  # DL / 12 = 1
    assert summer > equator > winter


def test_clip_zero_replaces_negative_values():
    # a negative k is used only to produce a negative raw value
    result = hamon(series([20.0]), 0.0, k=-1, clip_zero=True)
    assert result.iloc[0] == 0.0  # max(-3.490343, 0)


def test_clip_zero_false_keeps_negative_values():
    result = hamon(series([20.0]), 0.0, k=-1, clip_zero=False)
    # -1 * exp(1.25) = -3.490343
    assert result.iloc[0] == pytest.approx(-3.490343, rel=1e-5)


def test_series_index_is_preserved():
    tmean = series([5.0, 10.0, 15.0])
    result = hamon(tmean, 0.8)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


# LOOKS WRONG: method 1 states pt = 4.95 exp(0.062 T) / 16, I would expect / 100, because 13.97 = 0.55 in * 25.4 belongs with density / 100 and / 16 gives about 15 mm/d at 20 °C.
# LOOKS WRONG: method 2 states exp(17.27 T / (T + 273.3)), I would expect T + 237.3 in the exponent, because this is the Tetens saturation vapour pressure formula (273.3 belongs only in the 1 / (T + 273.3) factor).
# LOOKS WRONG: method 3 uses n, documented as actual sunshine duration, I would expect day length (possible daylight hours), because Hamon's D in Rosenberry et al. (2004) is hours of daylight.

# NOT SETTLED: method 3 with tmax and tmin given, should e_s be computed from tmean or as the mean of e_s(tmax) and e_s(tmin)?
# NOT SETTLED: method 3 with n=None, should the computed day length replace n, or is n required?
