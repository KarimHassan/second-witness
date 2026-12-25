import numpy as np
import pytest
import xarray as xr

from scores.probability.brier_impl import brier_score


def _fcst():
    return xr.DataArray(
        [[0.3, 0.5], [0.7, 1.0]],
        coords={"lat": [33, 45], "lon": [-30, 30]},
        dims=["lat", "lon"],
    )


def _obs():
    return xr.DataArray(
        [[0, 1], [0, 1]],
        coords={"lat": [33, 45], "lon": [-30, 30]},
        dims=["lat", "lon"],
    )


def test_mean_of_squared_errors_over_all_points():
    result = brier_score(_fcst(), _obs())
    assert result.dims == ()
    # (0.3^2 + 0.5^2 + 0.7^2 + 0^2) / 4 = (0.09 + 0.25 + 0.49 + 0) / 4 = 0.2075
    np.testing.assert_allclose(result.values, 0.2075)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["lon"]}, {"reduce_dims": ["lat"]}])
def test_score_by_longitude(kwargs):
    result = brier_score(_fcst(), _obs(), **kwargs)
    assert result.dims == ("lon",)
    # lon -30: (0.09 + 0.49) / 2 = 0.29; lon 30: (0.25 + 0) / 2 = 0.125
    np.testing.assert_allclose(result.sel(lon=[-30, 30]).values, [0.29, 0.125])


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["lat"]}, {"reduce_dims": ["lon"]}])
def test_score_by_latitude(kwargs):
    result = brier_score(_fcst(), _obs(), **kwargs)
    assert result.dims == ("lat",)
    # lat 33: (0.09 + 0.25) / 2 = 0.17; lat 45: (0.49 + 0) / 2 = 0.245
    np.testing.assert_allclose(result.sel(lat=[33, 45]).values, [0.17, 0.245])


def test_preserve_all_gives_pointwise_squared_error():
    result = brier_score(_fcst(), _obs(), preserve_dims="all")
    result = result.transpose("lat", "lon").sel(lat=[33, 45], lon=[-30, 30])
    # (0.3-0)^2, (0.5-1)^2, (0.7-0)^2, (1-1)^2
    np.testing.assert_allclose(result.values, [[0.09, 0.25], [0.49, 0.0]])


def test_latitude_weights():
    weights = xr.DataArray(np.cos(np.deg2rad([33, 45])), coords={"lat": [33, 45]}, dims=["lat"])
    result = brier_score(_fcst(), _obs(), weights=weights)
    # (cos33 * 0.17 + cos45 * 0.245) / (cos33 + cos45)
    # = (0.838671 * 0.17 + 0.707107 * 0.245) / 1.545777 = 0.20430831
    np.testing.assert_allclose(result.values, 0.20430831, rtol=1e-7)


def test_weights_form_a_normalised_weighted_mean():
    weights = xr.DataArray([1.0, 3.0], coords={"lat": [33, 45]}, dims=["lat"])
    result = brier_score(_fcst(), _obs(), weights=weights)
    # (1 * 0.17 + 3 * 0.245) / (1 + 3) = 0.905 / 4 = 0.22625
    np.testing.assert_allclose(result.values, 0.22625)


def test_zero_weight_excludes_points():
    weights = xr.DataArray([0.0, 2.0], coords={"lat": [33, 45]}, dims=["lat"])
    result = brier_score(_fcst(), _obs(), weights=weights)
    # only lat 45 counts: (0.49 + 0) / 2 = 0.245
    np.testing.assert_allclose(result.values, 0.245)


def test_input_dimension_order_does_not_matter():
    result = brier_score(_fcst().transpose("lon", "lat"), _obs())
    # same four squared errors: 0.83 / 4 = 0.2075
    np.testing.assert_allclose(result.values, 0.2075)


def test_perfect_forecast_scores_zero():
    result = brier_score(_obs().astype(float), _obs())
    # every error is 0
    np.testing.assert_allclose(result.values, 0.0)


def test_completely_wrong_forecast_scores_one():
    result = brier_score(1.0 - _obs(), _obs())
    # every squared error is 1
    np.testing.assert_allclose(result.values, 1.0)


def test_dataset_inputs_are_scored_per_variable():
    fcst = xr.Dataset({"a": _fcst(), "b": _obs().astype(float)})
    obs = xr.Dataset({"a": _obs(), "b": _obs()})
    result = brier_score(fcst, obs)
    # a: 0.83 / 4 = 0.2075; b: perfect forecast = 0
    np.testing.assert_allclose(result["a"].values, 0.2075)
    np.testing.assert_allclose(result["b"].values, 0.0)


@pytest.mark.parametrize("bad_value", [-0.1, 1.1])
def test_forecast_outside_unit_interval_raises(bad_value):
    fcst = xr.DataArray([0.5, bad_value], dims=["x"])
    obs = xr.DataArray([0, 1], dims=["x"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


@pytest.mark.parametrize("bad_value", [0.5, 2, -1])
def test_non_binary_observation_raises(bad_value):
    fcst = xr.DataArray([0.5, 0.5], dims=["x"])
    obs = xr.DataArray([0, bad_value], dims=["x"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


def test_fractional_observations_allowed_without_checks():
    fcst = xr.DataArray([0.2, 0.9], dims=["x"])
    obs = xr.DataArray([0.5, 0.6], dims=["x"])
    result = brier_score(fcst, obs, check_args=False)
    # ((0.2-0.5)^2 + (0.9-0.6)^2) / 2 = (0.09 + 0.09) / 2 = 0.09
    np.testing.assert_allclose(result.values, 0.09)


# LOOKS WRONG: preserve_dims='all' is said to give "the absolute error at each point", I would expect the squared error (forecast - observed)^2, as the documented equation and the Brier score require.
# LOOKS WRONG: Brier (1950) is cited for a one-term binary equation, I would expect a note that this is the half-score, because Brier's original sums over both categories and is twice as large for binary events (range 0 to 2).

# NOT SETTLED: NaN in fcst or obs is permitted but its effect on the mean is not stated; should such pairs be skipped or should the NaN propagate to the score?
