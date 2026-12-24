import numpy as np
import pandas as pd
import pytest

from pyet.radiation import hargreaves

# FAO-56 (Allen et al., 1998), Example 8: 3 September (J = 246), latitude 20 deg S,
# gives extraterrestrial radiation Ra = 32.2 MJ m-2 d-1.
LAT = np.deg2rad(-20.0)
DATE = "2015-09-03"
RA = 32.2

# Latent heat of vaporization near 20 degC [MJ kg-1].
# 2.45 (fixed) and 2.501 - 0.002361 * 20 = 2.45378 are both covered by RTOL.
LAMBDA = 2.452
RTOL = 5e-3


def series(value, periods=1):
    index = pd.date_range(DATE, periods=periods, freq="D")
    return pd.Series(value, index=index, dtype=float)


def run(tmean, tmax, tmin, **kwargs):
    return hargreaves(series(tmean), series(tmax), series(tmin), LAT, **kwargs)


def test_default_arguments_follow_documented_equation():
    # 0.0135 * 32.2 * (20 + 17.8) * sqrt(25 - 15) / 2.452
    # = 0.4347 * 37.8 * 3.162278 / 2.452 = 21.1915
    result = run(20, 25, 15)
    assert result.iloc[0] == pytest.approx(21.1915, rel=RTOL)


def test_method_0_with_custom_k():
    # 0.0023 * 32.2 * 37.8 * 3.162278 / 2.452
    # = 0.07406 * 37.8 * 3.162278 / 2.452 = 3.6104
    result = run(20, 25, 15, k=0.0023, method=0)
    assert result.iloc[0] == pytest.approx(3.6104, rel=RTOL)


def test_method_1_follows_documented_equation():
    # chs = 0.00185 * 10**2 - 0.0433 * 10 + 0.4023 = 0.185 - 0.433 + 0.4023 = 0.1543
    # PET = 0.1543 * 21.1915 = 3.2698
    result = run(20, 25, 15, method=1)
    assert result.iloc[0] == pytest.approx(3.2698, rel=RTOL)


@pytest.mark.parametrize(
    "tmax, tmin, chs",
    [
        # 0.00185 * 4**2 - 0.0433 * 4 + 0.4023 = 0.0296 - 0.1732 + 0.4023 = 0.2587
        (22.0, 18.0, 0.2587),
        # 0.00185 * 10**2 - 0.0433 * 10 + 0.4023 = 0.1543
        (25.0, 15.0, 0.1543),
        # 0.00185 * 16**2 - 0.0433 * 16 + 0.4023 = 0.4736 - 0.6928 + 0.4023 = 0.1831
        (28.0, 12.0, 0.1831),
    ],
)
def test_method_1_to_method_0_ratio_is_chs(tmax, tmin, chs):
    base = run(20, tmax, tmin, method=0)
    adjusted = run(20, tmax, tmin, method=1)
    assert adjusted.iloc[0] / base.iloc[0] == pytest.approx(chs, rel=1e-8)


def test_result_is_proportional_to_k():
    # 0.004 / 0.002 = 2
    low = run(20, 25, 15, k=0.002)
    high = run(20, 25, 15, k=0.004)
    assert high.iloc[0] / low.iloc[0] == pytest.approx(2.0, rel=1e-10)


def test_result_scales_with_square_root_of_temperature_range():
    # sqrt(28 - 12) / sqrt(22 - 18) = 4 / 2 = 2
    narrow = run(20, 22, 18)
    wide = run(20, 28, 12)
    assert wide.iloc[0] / narrow.iloc[0] == pytest.approx(2.0, rel=1e-10)


def test_negative_values_are_clipped_by_default():
    # tmean + 17.8 = -25 + 17.8 = -7.2 < 0, so the unclipped PET is negative
    result = run(-25, -20, -30)
    assert result.iloc[0] == 0.0


def test_negative_values_are_kept_without_clipping():
    # tmean + 17.8 = -7.2; all other factors are positive
    result = run(-25, -20, -30, clip_zero=False)
    assert result.iloc[0] < 0.0


def test_positive_values_are_unaffected_by_clipping():
    clipped = run(20, 25, 15, clip_zero=True)
    unclipped = run(20, 25, 15, clip_zero=False)
    assert clipped.iloc[0] == pytest.approx(unclipped.iloc[0], rel=1e-12)


def test_series_output_preserves_daily_index():
    tmean = series(20, periods=5)
    result = hargreaves(tmean, series(25, periods=5), series(15, periods=5), LAT)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    assert np.all(np.isfinite(result.to_numpy()))


# LOOKS WRONG: method 0 is documented as k * Ra * (Tmean+17.8) * sqrt(Tmax-Tmin) / lambda with default k=0.0135, I would expect about 0.0023 (or an extra radiation coefficient of about 0.17), because 0.0135 is the coefficient applied to solar radiation Rs, so using it directly with Ra overestimates PET about six-fold.

# NOT SETTLED: the latent heat of vaporization is not defined; should lambda be fixed at 2.45 MJ kg-1 or depend on tmean (for example 2.501 - 0.002361 * tmean)?
