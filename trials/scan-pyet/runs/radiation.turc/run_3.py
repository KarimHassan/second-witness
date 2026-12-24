import numpy as np
import pandas as pd
import pytest

from pyet.radiation import turc


def series(values):
    return pd.Series(
        values,
        index=pd.date_range("2001-06-01", periods=len(values), freq="D"),
        dtype=float,
    )


def check(result, expected):
    assert isinstance(result, pd.Series)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-8, atol=1e-10)


def test_humid_day():
    # 20/(20+15) = 4/7; 23.88*15 + 50 = 408.2
    # 0.013 * 4/7 * 408.2 = 3.0323428571
    result = turc(series([20]), series([15]), series([70]))
    check(result, [3.032342857142857])


def test_second_humid_day():
    # 25/40 = 0.625; 23.88*20 + 50 = 527.6
    # 0.013 * 0.625 * 527.6 = 4.28675
    result = turc(series([25]), series([20]), series([80]))
    check(result, [4.28675])


def test_dry_day_applies_humidity_correction():
    # humid value: 0.013 * 4/7 * 408.2 = 3.0323428571
    # correction: 1 + (50-30)/70 = 9/7
    # 3.0323428571 * 9/7 = 3.8987265306
    result = turc(series([20]), series([15]), series([30]))
    check(result, [3.898726530612245])


def test_very_dry_day():
    # 15/30 = 0.5; 23.88*10 + 50 = 288.8
    # 0.013 * 0.5 * 288.8 = 1.8772
    # correction: 1 + (50-15)/70 = 1.5; 1.8772 * 1.5 = 2.8158
    result = turc(series([15]), series([10]), series([15]))
    check(result, [2.8158])


def test_humidity_above_50_has_no_effect():
    # 30/45 = 2/3; 23.88*25 + 50 = 647
    # 0.013 * 2/3 * 647 = 5.6073333333 for every RH above 50
    result = turc(series([30, 30, 30]), series([25, 25, 25]), series([55, 75, 100]))
    check(result, [5.607333333333333] * 3)


def test_mixed_series_is_corrected_elementwise():
    # day 1 (RH 70): 0.013 * 4/7 * 408.2 = 3.0323428571
    # day 2 (RH 15): 0.013 * 0.5 * 288.8 * 1.5 = 2.8158
    # day 3 (RH 80): 0.013 * 0.625 * 527.6 = 4.28675
    result = turc(series([20, 15, 25]), series([15, 10, 20]), series([70, 15, 80]))
    check(result, [3.032342857142857, 2.8158, 4.28675])


def test_datetime_index_is_preserved():
    tmean = series([20, 25])
    result = turc(tmean, series([15, 20]), series([70, 30]))
    pd.testing.assert_index_equal(result.index, tmean.index)


@pytest.mark.parametrize(
    "rh, expected",
    [
        # 0.02 * 0.5 * 288.8 = 2.888
        (70, 2.888),
        # 2.888 * (1 + (50-15)/70) = 2.888 * 1.5 = 4.332
        (15, 4.332),
    ],
)
def test_custom_k_replaces_default_coefficient(rh, expected):
    result = turc(series([15]), series([10]), series([rh]), k=0.02)
    check(result, [expected])


def test_negative_values_are_clipped_by_default():
    # -5/(-5+15) = -0.5; 0.013 * -0.5 * 288.8 = -1.8772, clipped to 0
    result = turc(series([-5]), series([10]), series([70]))
    check(result, [0.0])


def test_negative_values_are_kept_without_clipping():
    # -5/10 = -0.5; 0.013 * -0.5 * 288.8 = -1.8772
    result = turc(series([-5]), series([10]), series([70]), clip_zero=False)
    check(result, [-1.8772])


def test_negative_dry_value_is_corrected_without_clipping():
    # -1.8772 * (1 + (50-15)/70) = -1.8772 * 1.5 = -2.8158
    result = turc(series([-5]), series([10]), series([15]), clip_zero=False)
    check(result, [-2.8158])


# LOOKS WRONG: the documented equations read k(...)(23.88Rs+50)0.013 with k=0.013 by default; I would expect k(T/(T+15))(23.88Rs+50) with no trailing 0.013, because McMahon S9.10 applies 0.013 only once and applying it twice makes PET about 77 times too small.
