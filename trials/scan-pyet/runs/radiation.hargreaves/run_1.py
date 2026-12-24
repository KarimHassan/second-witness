import numpy as np
import pandas as pd
import pytest

from pyet.radiation import hargreaves

# FAO-56 (Allen et al., 1998), Example 8: 20 deg S on 3 September (J = 246)
# gives Ra = 32.2 MJ m-2 d-1.
LAT = np.radians(-20.0)
DATE = "2015-09-03"

# tmean = 21.6 is used for absolute values because there
# 2.501 - 0.002361 * 21.6 = 2.4500, so a constant and a temperature-dependent
# latent heat of vaporization both give lambda = 2.45 MJ kg-1.


def series(*values, start=DATE):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(tmean, tmax, tmin, **kwargs):
    return hargreaves(series(tmean), series(tmax), series(tmin), LAT, **kwargs)


@pytest.mark.parametrize(
    "tmax, tmin, expected",
    [
        # 0.0135 * 32.2 * (21.6 + 17.8) * sqrt(9) / 2.45 = 20.972
        (26.6, 17.6, 20.972),
        # 0.0135 * 32.2 * (21.6 + 17.8) * sqrt(16) / 2.45 = 27.963
        (30.0, 14.0, 27.963),
    ],
)
def test_method_0_documented_equation(tmax, tmin, expected):
    result = run(21.6, tmax, tmin)
    assert result.iloc[0] == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize(
    "tmax, tmin, expected",
    [
        # chs = 0.00185*81 - 0.0433*9 + 0.4023 = 0.16245
        # 0.16245 * 20.972 = 3.4069
        (26.6, 17.6, 3.4069),
        # chs = 0.00185*256 - 0.0433*16 + 0.4023 = 0.1831
        # 0.1831 * 27.963 = 5.1200
        (30.0, 14.0, 5.1200),
    ],
)
def test_method_1_documented_equation(tmax, tmin, expected):
    result = run(21.6, tmax, tmin, method=1)
    assert result.iloc[0] == pytest.approx(expected, rel=5e-3)


def test_custom_k():
    # 0.0023 * 32.2 * 39.4 * 3 / 2.45 = 3.5730
    result = run(21.6, 26.6, 17.6, k=0.0023)
    assert result.iloc[0] == pytest.approx(3.5730, rel=5e-3)


def test_method_1_to_method_0_ratio_is_chs_for_each_day():
    tmean = series(10.0, 15.0, 20.0)
    tmax = series(12.0, 21.0, 30.0)
    tmin = series(8.0, 9.0, 10.0)
    base = hargreaves(tmean, tmax, tmin, LAT, method=0)
    adjusted = hargreaves(tmean, tmax, tmin, LAT, method=1)
    # TD = 4:  0.00185*16  - 0.0433*4  + 0.4023 = 0.2587
    # TD = 12: 0.00185*144 - 0.0433*12 + 0.4023 = 0.1491
    # TD = 20: 0.00185*400 - 0.0433*20 + 0.4023 = 0.2763
    np.testing.assert_allclose(
        (adjusted / base).to_numpy(), [0.2587, 0.1491, 0.2763], rtol=1e-6
    )


def test_scales_with_square_root_of_temperature_range():
    narrow = run(15.0, 17.0, 13.0)
    wide = run(15.0, 23.0, 7.0)
    # sqrt(16) / sqrt(4) = 2
    assert wide.iloc[0] / narrow.iloc[0] == pytest.approx(2.0, rel=1e-8)


def test_zero_when_tmean_is_minus_17_8():
    # -17.8 + 17.8 = 0
    result = run(-17.8, -13.0, -22.0)
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-10)


def test_negative_values_clipped_by_default():
    # -25 + 17.8 = -7.2, so the unclipped value is negative
    result = run(-25.0, -20.0, -30.0)
    assert result.iloc[0] == 0.0


def test_negative_values_kept_without_clipping():
    # -25 + 17.8 = -7.2, so the value is negative
    result = run(-25.0, -20.0, -30.0, clip_zero=False)
    assert result.iloc[0] < 0.0


def test_returns_series_with_input_index():
    tmean = series(20.0, 21.0, 22.0)
    result = hargreaves(tmean, tmean + 5.0, tmean - 5.0, LAT)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


# LOOKS WRONG: method 0 is documented as k*Ra*(Tmean+17.8)*sqrt(TD)/lambda with k=0.0135, but I would expect a radiation coefficient of about 0.17 as well (overall about 0.0023), because 0.0135 converts solar radiation, not Ra*sqrt(TD), so the stated form gives about 21 mm/d in the example tested above (the method 0 tests only confirm the documented form, not that it is physically right).

# NOT SETTLED: latent heat of vaporization: should lambda be a constant 2.45 MJ kg-1 or depend on tmean (e.g. 2.501 - 0.002361*tmean)?
