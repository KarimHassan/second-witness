import numpy as np
import pandas as pd
import pytest

from pyet.temperature import haude


def _series(values, start="2001-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_returns_series_with_input_index():
    tmean = _series([10.0, 20.0, 30.0])
    result = haude(tmean, 50.0)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_positive_when_air_is_unsaturated():
    result = haude(_series([10.0, 20.0, 30.0]), 50.0)
    # k * f * es * (1 - 50/100) > 0 for a positive factor f
    assert np.all(result.to_numpy() > 0)


def test_zero_at_saturation():
    result = haude(_series([10.0, 20.0, 30.0]), 100.0)
    # es - ea = es * (1 - 100/100) = 0
    np.testing.assert_allclose(result.to_numpy(), 0.0, atol=1e-12)


def test_proportional_to_vapour_pressure_deficit_from_humidity():
    tmean = _series([20.0, 20.0, 20.0])
    rh = _series([0.0, 50.0, 80.0])
    result = haude(tmean, rh).to_numpy()
    # deficit / es = 1 - rh/100 = 1.0, 0.5, 0.2
    np.testing.assert_allclose(result[1] / result[0], 0.5, rtol=1e-9)
    np.testing.assert_allclose(result[2] / result[0], 0.2, rtol=1e-9)


def test_temperature_dependence_follows_saturation_vapour_pressure():
    result = haude(_series([10.0, 20.0, 30.0]), 50.0).to_numpy()
    # es(T) = 0.6108 * exp(17.27 T / (T + 237.3)) kPa (FAO-56)
    # es(10) = 1.2280, es(20) = 2.3383, es(30) = 4.2431
    # es(20) / es(10) = 2.3383 / 1.2280 = 1.9042
    # es(30) / es(10) = 4.2431 / 1.2280 = 3.4553
    # tolerance covers the small differences between standard es formulas
    np.testing.assert_allclose(result[1] / result[0], 1.9042, rtol=5e-3)
    np.testing.assert_allclose(result[2] / result[0], 3.4553, rtol=5e-3)


def test_series_rh_matches_scalar_rh():
    tmean = _series([15.0, 20.0, 25.0])
    from_scalar = haude(tmean, 60.0)
    from_series = haude(tmean, _series([60.0, 60.0, 60.0]))
    # the same humidity on every day must give the same PET
    np.testing.assert_allclose(from_series.to_numpy(), from_scalar.to_numpy())


def test_default_k_is_one():
    tmean = _series([15.0, 25.0])
    # k = 1 is the documented default
    np.testing.assert_allclose(
        haude(tmean, 50.0).to_numpy(), haude(tmean, 50.0, k=1).to_numpy()
    )


@pytest.mark.parametrize("k", [0.5, 2.0])
def test_k_scales_result_linearly(k):
    tmean = _series([15.0, 25.0])
    base = haude(tmean, 50.0).to_numpy()
    # PET(k) = k * PET(1)
    np.testing.assert_allclose(haude(tmean, 50.0, k=k).to_numpy(), k * base)


def test_clip_zero_replaces_negative_values():
    tmean = _series([20.0, 20.0])
    rh = _series([110.0, 50.0])
    result = haude(tmean, rh).to_numpy()
    # day 1: es * (1 - 1.10) = -0.10 es < 0, clipped to 0
    # day 2: es * (1 - 0.50) = 0.50 es > 0, unchanged
    assert result[0] == 0.0
    assert result[1] > 0.0


def test_clip_zero_false_keeps_negative_values():
    tmean = _series([20.0, 20.0])
    rh = _series([110.0, 90.0])
    result = haude(tmean, rh, clip_zero=False).to_numpy()
    # deficit / es = 1 - 1.10 = -0.10 and 1 - 0.90 = 0.10
    assert result[0] < 0.0
    np.testing.assert_allclose(result[0], -result[1], rtol=1e-9)


# LOOKS WRONG: the parameter is named `tmean`, but it is documented as the 2pm or daily maximum temperature; a name such as `t14` or `tmax` would be expected, because users may pass the daily mean and get too low a PET.

# NOT SETTLED: the equation uses `f` without defining it, so absolute PET values are untested here; which Haude factors should apply (monthly values, source table and land cover)?
