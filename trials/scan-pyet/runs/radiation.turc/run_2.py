import numpy as np
import pandas as pd
import pytest

from pyet.radiation import turc


def series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected):
    assert isinstance(result, pd.Series)
    assert len(result) == len(expected)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6, atol=1e-12)


def test_humid_day_uses_coefficient_once():
    # 0.013 * 20/35 * (23.88*15 + 50) = 0.013 * 4/7 * 408.2 = 3.032342857
    result = turc(series([20]), series([15]), series([70]))
    check(result, [3.032342857])


def test_dry_day_applies_humidity_correction():
    # 3.032342857 * (1 + (50-30)/70) = 3.032342857 * 9/7 = 3.898726531
    result = turc(series([20]), series([15]), series([30]))
    check(result, [3.898726531])


def test_very_dry_hot_day():
    # 0.013 * 30/45 * (23.88*25 + 50) = 0.013 * 2/3 * 647 = 5.607333333
    # 5.607333333 * (1 + 35/70) = 8.411
    result = turc(series([30]), series([25]), series([15]))
    check(result, [8.411])


def test_relative_humidity_of_50_has_no_correction():
    # Both branches agree at RH=50: 0.013 * 15/30 * (238.8 + 50) = 1.8772
    result = turc(series([15]), series([10]), series([50]))
    check(result, [1.8772])


def test_humidity_correction_is_applied_elementwise():
    tmean = series([20, 25, 10, 30])
    rs = series([15, 20, 8, 25])
    rh = series([70, 60, 40, 15])
    expected = [
        3.032342857,  # 0.013 * 4/7 * 408.2
        4.28675,  # 0.013 * 25/40 * (477.6 + 50 = 527.6)
        1.432466286,  # 0.013 * 10/25 * (191.04 + 50 = 241.04) * 8/7
        8.411,  # 0.013 * 2/3 * 647 * 1.5
    ]
    result = turc(tmean, rs, rh)
    check(result, expected)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_custom_k_replaces_default_coefficient():
    # 0.01 * 4/7 * 408.2 = 2.332571429
    result = turc(series([20]), series([15]), series([70]), k=0.01)
    check(result, [2.332571429])


def test_custom_k_on_dry_day():
    # 0.01 * 4/7 * 408.2 * 9/7 = 2.998 969 6... = 2.332571429 * 9/7 = 2.999020408
    result = turc(series([20]), series([15]), series([30]), k=0.01)
    check(result, [2.999020408])


def test_negative_values_are_clipped_by_default():
    # raw: 0.013 * (-5/10) * 288.8 = -1.8772 -> 0
    # raw: -1.8772 * 9/7 = -2.413542857 -> 0
    result = turc(series([-5, -5]), series([10, 10]), series([70, 30]))
    check(result, [0.0, 0.0])


def test_negative_values_are_kept_without_clipping():
    # 0.013 * (-5/10) * 288.8 = -1.8772
    # -1.8772 * 9/7 = -2.413542857
    result = turc(
        series([-5, -5]), series([10, 10]), series([70, 30]), clip_zero=False
    )
    check(result, [-1.8772, -2.413542857])


def test_zero_temperature_gives_zero():
    # 0/(0+15) = 0, so PET = 0
    result = turc(series([0]), series([10]), series([70]))
    check(result, [0.0])


# LOOKS WRONG: both documented equations multiply by k and again by 0.013 while k defaults to 0.013; I expect PET = k*(T/(T+15))*(23.88*Rs+50) (times the humidity factor when RH<50), because McMahon S9.10 and S9.11 apply 0.013 only once.

# NOT SETTLED: below -15 °C the ratio T/(T+15) turns positive, so clip_zero does not remove the resulting PET; should such cold days return the raw equation value, zero, or missing?
