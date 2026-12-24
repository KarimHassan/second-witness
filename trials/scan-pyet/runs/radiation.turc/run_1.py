import numpy as np
import pandas as pd
import pytest

from pyet.radiation import turc


# Expected values follow McMahon et al. (2013), eqs. S9.10 and S9.11,
# with the coefficient 0.013 applied once, through k:
#   RH >= 50: PET = k * T/(T+15) * (23.88*Rs + 50)
#   RH <  50: PET = k * (1 + (50-RH)/70) * T/(T+15) * (23.88*Rs + 50)


def series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(tmean, rs, rh, **kwargs):
    return turc(series(tmean), series(rs), series(rh), **kwargs)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-6, atol=1e-10
    )


def test_humid_day():
    # 0.013 * 25/40 * (23.88*20 + 50) = 0.013 * 0.625 * 527.6 = 4.28675
    check(run([25], [20], [70]), [4.28675])


def test_dry_day():
    # 4.28675 * (1 + (50-30)/70) = 4.28675 * 9/7 = 5.5115357142857
    check(run([25], [20], [30]), [5.5115357142857])


def test_zero_relative_humidity():
    # 4.28675 * (1 + 50/70) = 4.28675 * 12/7 = 7.3487142857143
    check(run([25], [20], [0]), [7.3487142857143])


def test_relative_humidity_fifty():
    # Both equations agree at RH=50 because the humidity factor is 1:
    # 0.013 * 0.625 * 527.6 = 4.28675
    check(run([25], [20], [50]), [4.28675])


def test_saturated_air_has_no_humidity_adjustment():
    # RH=100 uses the RH > 50 equation: 0.013 * 0.625 * 527.6 = 4.28675
    check(run([25], [20], [100]), [4.28675])


def test_mixed_humidity_series():
    # day 1: 0.013 * 15/30 * (238.8+50) = 0.013 * 0.5 * 288.8 = 1.8772
    # day 2: 1.8772 * (1 + (50-43)/70) = 1.8772 * 1.1 = 2.06492
    # day 3: 0.013 * 25/40 * 527.6 = 4.28675
    check(
        run([15, 15, 25], [10, 10, 20], [80, 43, 60]),
        [1.8772, 2.06492, 4.28675],
    )


def test_returns_series_with_input_index():
    tmean = series([15, 25])
    result = turc(tmean, series([10, 20]), series([80, 30]))
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)


def test_custom_k_humid_day():
    # 0.0133 * 0.625 * 527.6 = 0.0133 * 329.75 = 4.385675
    check(run([25], [20], [70], k=0.0133), [4.385675])


def test_custom_k_dry_day():
    # 4.385675 * 9/7 = 5.6387250
    check(run([25], [20], [30], k=0.0133), [4.385675 * 9 / 7])


def test_zero_temperature_gives_zero():
    # T/(T+15) = 0/15 = 0
    check(run([0, 0], [10, 10], [80, 30]), [0.0, 0.0])


def test_negative_values_clipped_by_default():
    # T=-5 gives T/(T+15) = -0.5, so both raw values are negative
    check(run([-5, -5], [10, 10], [80, 30]), [0.0, 0.0])


@pytest.mark.parametrize(
    "rh, expected",
    [
        # 0.013 * (-5/10) * 288.8 = -1.8772
        (80, -1.8772),
        # -1.8772 * 9/7 = -2.4135428571429
        (30, -2.4135428571429),
    ],
)
def test_negative_values_kept_without_clipping(rh, expected):
    check(run([-5], [10], [rh], clip_zero=False), [expected])


def test_zero_radiation_still_uses_offset():
    # 0.013 * 0.5 * (23.88*0 + 50) = 0.013 * 25 = 0.325
    check(run([15], [0], [80]), [0.325])


# LOOKS WRONG: the Notes equations write PET = k(...)(23.88Rs+50)0.013 with default k=0.013, expected 0.013 (= k) only once, because McMahon S9.10/S9.11 apply it once and applying it twice makes PET about 77 times too small.
