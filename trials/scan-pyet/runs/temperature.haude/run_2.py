import numpy as np
import pandas as pd
import pytest

from pyet.temperature import haude


def make_series(values, start="2001-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


# Saturation vapour pressure (FAO-56 form), in hPa:
# es(T) = 6.108 * exp(17.27 * T / (T + 237.3))
# es(10) = 12.280, es(20) = 23.383, es(30) = 42.431
# The factor f is not given in the documentation, so most tests compare
# results within a single month, where f cancels.


def test_returns_series_with_same_index():
    tmean = make_series([10.0, 20.0, 30.0])
    rh = make_series([80.0, 50.0, 40.0])

    result = haude(tmean, rh)

    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)
    assert np.isfinite(result.to_numpy()).all()


def test_proportional_to_vapour_pressure_deficit():
    tmean = make_series([20.0, 30.0, 10.0])
    rh = make_series([50.0, 40.0, 80.0])

    result = haude(tmean, rh).to_numpy()

    # deficit(20, 50) = 23.383 * 0.50 = 11.691 hPa
    # deficit(30, 40) = 42.431 * 0.60 = 25.459 hPa
    # deficit(10, 80) = 12.280 * 0.20 =  2.456 hPa
    assert result[0] > 0
    # 25.459 / 11.691 = 2.1776
    assert result[1] / result[0] == pytest.approx(2.1776, rel=0.01)
    # 2.456 / 11.691 = 0.2101
    assert result[2] / result[0] == pytest.approx(0.2101, rel=0.01)


def test_magnitude_matches_haude_factor_with_deficit_in_hpa():
    tmean = make_series([20.0])
    rh = make_series([50.0])

    result = haude(tmean, rh)

    # Published Haude factors are of order 0.2 to 0.4 mm d-1 hPa-1.
    # A generous bracket of 0.15 to 0.45 times 11.691 hPa gives
    # 1.75 to 5.26 mm d-1.
    assert 1.75 < result.iloc[0] < 5.26


def test_scalar_rh_matches_series_rh():
    tmean = make_series([10.0, 20.0, 30.0])

    scalar = haude(tmean, 50.0)
    series = haude(tmean, make_series([50.0, 50.0, 50.0]))

    np.testing.assert_allclose(scalar.to_numpy(), series.to_numpy())


def test_linear_in_relative_humidity():
    tmean = make_series([20.0, 20.0, 20.0])
    rh = make_series([20.0, 60.0, 80.0])

    result = haude(tmean, rh).to_numpy()

    # (1 - 0.60) / (1 - 0.20) = 0.5
    assert result[1] / result[0] == pytest.approx(0.5)
    # (1 - 0.80) / (1 - 0.20) = 0.25
    assert result[2] / result[0] == pytest.approx(0.25)


def test_saturated_air_gives_zero():
    tmean = make_series([10.0, 20.0, 30.0])

    result = haude(tmean, 100.0)

    # es - ea = es * (1 - 100/100) = 0
    np.testing.assert_allclose(result.to_numpy(), 0.0, atol=1e-12)


@pytest.mark.parametrize("k", [0.5, 1.0, 2.5])
def test_k_scales_result_linearly(k):
    tmean = make_series([10.0, 20.0, 30.0])
    rh = make_series([80.0, 50.0, 40.0])

    base = haude(tmean, rh)
    scaled = haude(tmean, rh, k=k)

    # PET(k) = k * PET(1)
    np.testing.assert_allclose(scaled.to_numpy(), k * base.to_numpy())


def test_negative_values_clipped_by_default():
    tmean = make_series([20.0, 20.0])
    rh = make_series([110.0, 50.0])

    result = haude(tmean, rh)

    # 23.383 * (1 - 1.10) < 0, so it is replaced with 0
    assert result.iloc[0] == 0.0
    assert result.iloc[1] > 0.0


def test_clip_zero_false_keeps_negative_values():
    tmean = make_series([20.0, 20.0])
    rh = make_series([110.0, 50.0])

    result = haude(tmean, rh, clip_zero=False)

    # (1 - 1.10) / (1 - 0.50) = -0.2
    assert result.iloc[0] / result.iloc[1] == pytest.approx(-0.2)


def test_inputs_are_not_modified():
    tmean = make_series([10.0, 20.0, 30.0])
    rh = make_series([80.0, 50.0, 40.0])
    tmean_before = tmean.copy()
    rh_before = rh.copy()

    haude(tmean, rh)

    pd.testing.assert_series_equal(tmean, tmean_before)
    pd.testing.assert_series_equal(rh, rh_before)


# LOOKS WRONG: the equation PET = k * f * (e_s - e_a) never defines f, I would expect its values, units and source table, because the absolute result cannot be verified without them.
# LOOKS WRONG: tmean is "temperature at 2pm or maximum daily temperature", I would expect the 2pm temperature or a stated approximation, because Haude pairs it with 2pm humidity and the daily maximum can raise the deficit.
# LOOKS WRONG: e_s and e_a have no stated unit or formula, I would expect hPa to be specified, because Haude factors are per hPa and using kPa would make PET ten times too small.
# LOOKS WRONG: the temperature argument is named tmean, I would expect a name indicating 2pm or maximum temperature, because users may pass the daily mean and underestimate PET.

# NOT SETTLED: the value of f, which may depend on month and vegetation; which Haude factor table and land cover should the function use?
