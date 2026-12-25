import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import multiplicative_bias

TIMES = ["2024-01-01", "2024-01-02"]
LATS = [-35, -30, -25]
LONS = [140, 150]


def _grid(values):
    return xr.DataArray(
        values,
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
        dims=["time", "lat", "lon"],
    )


def _obs():
    return _grid(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ]
    )


def _fcst():
    return _grid(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ]
    )


def _lat_weights():
    return xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])


def _line(values):
    return xr.DataArray(values, coords={"x": np.arange(len(values))}, dims=["x"])


def test_default_reduces_all_dimensions():
    result = multiplicative_bias(_fcst(), _obs())
    assert result.dims == ()
    # sum(fcst) = 13.3 + 14.2 = 27.5; sum(obs) = 12.3 + 15.3 = 27.6; N = 12 cancels
    np.testing.assert_allclose(result.values, 27.5 / 27.6, rtol=1e-12)


def test_is_ratio_of_means_not_mean_of_ratios():
    result = multiplicative_bias(_line([2.0, 9.0]), _line([1.0, 9.0]))
    # (2 + 9) / (1 + 9) = 1.1; the mean of ratios would be 1.5
    np.testing.assert_allclose(result.values, 1.1, rtol=1e-12)


def test_perfect_forecast_is_one():
    result = multiplicative_bias(_obs(), _obs())
    # mean(obs) / mean(obs) = 1
    np.testing.assert_allclose(result.values, 1.0, rtol=1e-12)


@pytest.mark.parametrize("factor", [0.0, 0.5, 2.0, 10.0])
def test_scaled_forecast_returns_scale_factor(factor):
    result = multiplicative_bias(_obs() * factor, _obs())
    # mean(k * obs) / mean(obs) = k
    np.testing.assert_allclose(result.values, factor, rtol=1e-12)


def test_preserve_time():
    result = multiplicative_bias(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    assert list(result["time"].values) == TIMES
    # day 1: 13.3 / 12.3; day 2: 14.2 / 15.3
    np.testing.assert_allclose(result.values, [13.3 / 12.3, 14.2 / 15.3], rtol=1e-12)


def test_reduce_time_and_lon_preserves_lat():
    result = multiplicative_bias(_fcst(), _obs(), reduce_dims=["time", "lon"])
    assert result.dims == ("lat",)
    assert list(result["lat"].values) == LATS
    # fcst sums by lat: 4.4, 9.3, 13.8; obs sums by lat: 5.2, 9.2, 13.2
    np.testing.assert_allclose(result.values, [4.4 / 5.2, 9.3 / 9.2, 13.8 / 13.2], rtol=1e-12)


def test_reduce_single_dim_given_as_string():
    result = multiplicative_bias(_fcst(), _obs(), reduce_dims="lon")
    assert set(result.dims) == {"time", "lat"}
    # each entry is (sum of fcst over lon) / (sum of obs over lon)
    expected = [
        [2.3 / 2.1, 4.4 / 4.1, 6.6 / 6.1],
        [2.1 / 3.1, 4.9 / 5.1, 7.2 / 7.1],
    ]
    np.testing.assert_allclose(result.transpose("time", "lat").values, expected, rtol=1e-12)


def test_preserve_all_gives_pointwise_ratio():
    result = multiplicative_bias(_fcst(), _obs(), preserve_dims="all")
    assert set(result.dims) == {"time", "lat", "lon"}
    # with N = 1 at each point the equation is x_i / y_i
    expected = [
        [[1.3 / 1.0, 1.0 / 1.1], [1.7 / 2.0, 2.7 / 2.1], [3.6 / 3.0, 3.0 / 3.1]],
        [[1.0 / 1.5, 1.1 / 1.6], [2.2 / 2.5, 2.7 / 2.6], [3.3 / 3.5, 3.9 / 3.6]],
    ]
    np.testing.assert_allclose(result.transpose("time", "lat", "lon").values, expected, rtol=1e-12)


def test_latitude_weights():
    result = multiplicative_bias(_fcst(), _obs(), weights=_lat_weights())
    w = np.cos(np.deg2rad([35, 30, 25]))
    # sum(w * fcst sums by lat) / sum(w * obs sums by lat), about 0.99896924
    expected = (w[0] * 4.4 + w[1] * 9.3 + w[2] * 13.8) / (w[0] * 5.2 + w[1] * 9.2 + w[2] * 13.2)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12)
    np.testing.assert_allclose(result.values, 0.99896924, atol=5e-9)


def test_unequal_weights_hand_computed():
    result = multiplicative_bias(_line([2.0, 6.0]), _line([1.0, 2.0]), weights=_line([3.0, 1.0]))
    # weighted mean fcst = (3*2 + 1*6) / 4 = 3; obs = (3*1 + 1*2) / 4 = 1.25; 3 / 1.25 = 2.4
    np.testing.assert_allclose(result.values, 2.4, rtol=1e-12)


def test_zero_weight_excludes_point():
    result = multiplicative_bias(_line([2.0, 100.0]), _line([4.0, 1.0]), weights=_line([1.0, 0.0]))
    # (1*2 + 0*100) / (1*4 + 0*1) = 0.5
    np.testing.assert_allclose(result.values, 0.5, rtol=1e-12)


@pytest.mark.parametrize("scale", [0.1, 1.0, 7.0])
def test_constant_weights_match_unweighted(scale):
    weights = xr.ones_like(_obs()) * scale
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # the constant weight cancels, leaving 27.5 / 27.6
    np.testing.assert_allclose(result.values, 27.5 / 27.6, rtol=1e-12)


def test_weights_with_preserved_dimension():
    result = multiplicative_bias(_fcst(), _obs(), preserve_dims="lat", weights=_lat_weights())
    # the weight is constant within each latitude, so it cancels
    np.testing.assert_allclose(result.values, [4.4 / 5.2, 9.3 / 9.2, 13.8 / 13.2], rtol=1e-12)


def test_zero_mean_obs_with_positive_forecast_is_inf():
    result = multiplicative_bias(_line([1.0, 2.0]), _line([0.0, 0.0]))
    # 1.5 / 0 = inf, as documented
    assert np.isposinf(result.values)


def test_individual_zero_obs_with_nonzero_mean_is_finite():
    result = multiplicative_bias(_line([1.0, 3.0]), _line([0.0, 2.0]))
    # mean(fcst) = 2; mean(obs) = 1; ratio = 2
    np.testing.assert_allclose(result.values, 2.0, rtol=1e-12)


def test_inputs_are_not_modified():
    fcst, obs, weights = _fcst(), _obs(), _lat_weights()
    multiplicative_bias(fcst, obs, weights=weights)
    xr.testing.assert_identical(fcst, _fcst())
    xr.testing.assert_identical(obs, _obs())
    xr.testing.assert_identical(weights, _lat_weights())


# LOOKS WRONG: "Will return a np.inf where the mean of `obs` ... is 0", I would expect this only when the forecast mean is positive, because the documented equation gives an undefined 0/0 (NaN) when both means are 0.

# NOT SETTLED: a NaN in only one of fcst or obs at a point, should that pair be dropped from both means, should each mean skip only its own NaNs, or should the result be NaN?
