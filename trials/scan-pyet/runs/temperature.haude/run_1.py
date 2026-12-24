import numpy as np
import pandas as pd
import pytest

from pyet.temperature import haude

# Definitions used for the expected values:
#   PET = k * f * (e_s - e_a), with e_s and e_a in hPa
#   e_s(T) = 6.108 * exp(17.27 * T / (T + 237.3)) hPa   (FAO-56 eq. 11, in hPa)
#   e_a = e_s * rh / 100
#   f = monthly Haude factor for grass, as tabulated by DVWK for April to September:
#       Apr 0.29, May 0.29, Jun 0.28, Jul 0.26, Aug 0.25, Sep 0.23
# e_s(10) = 12.2796 hPa, e_s(20) = 23.3828 hPa, e_s(30) = 42.4307 hPa
# rel=5e-3 allows for the small differences between saturation vapour pressure formulas.
REL = 5e-3


def series(values, start="2001-04-10"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "date, expected",
    [
        ("2001-04-15", 3.3905),  # 0.29 * 23.3828 * 0.5
        ("2001-05-15", 3.3905),  # 0.29 * 23.3828 * 0.5
        ("2001-06-15", 3.2736),  # 0.28 * 23.3828 * 0.5
        ("2001-07-15", 3.0398),  # 0.26 * 23.3828 * 0.5
        ("2001-08-15", 2.9229),  # 0.25 * 23.3828 * 0.5
        ("2001-09-15", 2.6890),  # 0.23 * 23.3828 * 0.5
    ],
)
def test_growing_season_monthly_values(date, expected):
    result = haude(series([20.0], date), series([50.0], date))
    assert result.iloc[0] == pytest.approx(expected, rel=REL)


def test_several_temperatures_and_humidities():
    tmean = series([10.0, 20.0, 30.0])
    rh = series([70.0, 50.0, 40.0])
    expected = [
        1.0683,  # 0.29 * 12.2796 * 0.30
        3.3905,  # 0.29 * 23.3828 * 0.50
        7.3829,  # 0.29 * 42.4307 * 0.60
    ]
    result = haude(tmean, rh)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=REL)


def test_factor_follows_each_date_across_month_boundary():
    tmean = series([20.0, 20.0], "2001-06-30")
    rh = series([50.0, 50.0], "2001-06-30")
    expected = [
        3.2736,  # June: 0.28 * 23.3828 * 0.5
        3.0398,  # July: 0.26 * 23.3828 * 0.5
    ]
    result = haude(tmean, rh)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=REL)


def test_float_rh_applies_to_all_days():
    result = haude(series([10.0, 30.0]), 40.0)
    expected = [
        2.1367,  # 0.29 * 12.2796 * 0.60
        7.3829,  # 0.29 * 42.4307 * 0.60
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=REL)


def test_returns_series_with_input_index():
    tmean = series([15.0, 18.0, 21.0])
    result = haude(tmean, series([60.0, 65.0, 70.0]))
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_saturated_air_gives_zero():
    result = haude(series([5.0, 20.0, 35.0]), 100.0)
    # e_s - e_a = e_s - e_s * 100 / 100 = 0
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0, 0.0], atol=1e-10)


def test_pet_is_proportional_to_humidity_deficit():
    tmean = series([25.0])
    dry = haude(tmean, 20.0)
    humid = haude(tmean, 60.0)
    # (1 - 0.20) / (1 - 0.60) = 2
    np.testing.assert_allclose(dry.to_numpy(), 2.0 * humid.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("k", [0.5, 1.0, 1.7])
def test_k_scales_result(k):
    result = haude(series([20.0]), 50.0, k=k)
    # k * 0.29 * 23.3828 * 0.5 = k * 3.3905
    assert result.iloc[0] == pytest.approx(k * 3.3905, rel=REL)


def test_clip_zero_default_replaces_negative_values():
    # rh slightly above saturation, as from sensor error, gives a negative deficit
    result = haude(series([20.0, 20.0]), series([110.0, 50.0]))
    expected = [
        0.0,  # 0.29 * 23.3828 * (-0.10) = -0.6781, clipped to 0
        3.3905,  # 0.29 * 23.3828 * 0.50
    ]
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=REL, atol=1e-10)


def test_clip_zero_false_keeps_negative_values():
    result = haude(series([20.0]), 110.0, clip_zero=False)
    # 0.29 * 23.3828 * (1 - 1.10) = -0.6781
    assert result.iloc[0] == pytest.approx(-0.6781, rel=REL)


# LOOKS WRONG: the equation uses f without defining it, and I would expect its values, its dependence on month and its vegetation type to be documented, because they directly set the result.
# LOOKS WRONG: e_s and e_a have no stated unit or formula, whereas I would expect hPa for Haude factors, because using kPa would make PET ten times too small.
# LOOKS WRONG: the argument is named tmean but is described as the 2pm or maximum temperature, so I would expect a different name or an explicit warning, because users may pass the daily mean and underestimate PET.

# NOT SETTLED: published Haude factor tables differ by vegetation and source, especially outside April to September, so which table and which October to March values should this function use?
