import numpy as np
import pytest
import xarray as xr

from scores.probability.brier_impl import brier_score


def _grid(values):
    return xr.DataArray(
        values,
        coords={"lat": [33, 45], "lon": [-30, 30]},
        dims=["lat", "lon"],
    )


def _fcst():
    return _grid([[0.3, 0.5], [0.7, 1.0]])


def _obs():
    return _grid([[0, 1], [0, 1]])


def test_mean_of_squared_errors_over_all_dims():
    result = brier_score(_fcst(), _obs())
    assert result.dims == ()
    # (0.3^2 + 0.5^2 + 0.7^2 + 0^2) / 4 = (0.09 + 0.25 + 0.49 + 0) / 4 = 0.2075
    np.testing.assert_allclose(result.values, 0.2075)


@pytest.mark.parametrize(
    "fcst_value, obs_value, expected",
    [
        (0.0, 0, 0.0),  # (0 - 0)^2 = 0
        (1.0, 1, 0.0),  # (1 - 1)^2 = 0
        (0.0, 1, 1.0),  # (0 - 1)^2 = 1
        (1.0, 0, 1.0),  # (1 - 0)^2 = 1
        (0.5, 0, 0.25),  # (0.5 - 0)^2 = 0.25
        (0.5, 1, 0.25),  # (0.5 - 1)^2 = 0.25
        (0.8, 1, 0.04),  # (0.8 - 1)^2 = 0.04
        (0.8, 0, 0.64),  # (0.8 - 0)^2 = 0.64
    ],
)
def test_single_forecast_observation_pair(fcst_value, obs_value, expected):
    fcst = xr.DataArray([fcst_value], dims=["time"])
    obs = xr.DataArray([obs_value], dims=["time"])
    result = brier_score(fcst, obs)
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_preserve_lon():
    result = brier_score(_fcst(), _obs(), preserve_dims=["lon"])
    assert result.dims == ("lon",)
    np.testing.assert_array_equal(result["lon"].values, [-30, 30])
    # lon=-30: (0.09 + 0.49) / 2 = 0.29; lon=30: (0.25 + 0) / 2 = 0.125
    np.testing.assert_allclose(result.values, [0.29, 0.125])


def test_reduce_lon():
    result = brier_score(_fcst(), _obs(), reduce_dims=["lon"])
    assert result.dims == ("lat",)
    np.testing.assert_array_equal(result["lat"].values, [33, 45])
    # lat=33: (0.09 + 0.25) / 2 = 0.17; lat=45: (0.49 + 0) / 2 = 0.245
    np.testing.assert_allclose(result.values, [0.17, 0.245])


def test_preserve_all_gives_squared_error_at_each_point():
    result = brier_score(_fcst(), _obs(), preserve_dims="all")
    result = result.transpose("lat", "lon")
    # n = 1 at each point: [[0.3^2, (0.5-1)^2], [0.7^2, (1-1)^2]]
    np.testing.assert_allclose(result.values, [[0.09, 0.25], [0.49, 0.0]], atol=1e-12)


def test_latitude_weights():
    weights = xr.DataArray(
        np.cos(np.deg2rad([33, 45])), coords={"lat": [33, 45]}, dims=["lat"]
    )
    result = brier_score(_fcst(), _obs(), weights=weights)
    # w = cos(33 deg), cos(45 deg) = 0.83867057, 0.70710678
    # row means = 0.17, 0.245
    # (0.83867057*0.17 + 0.70710678*0.245) / (0.83867057 + 0.70710678) = 0.20430831
    np.testing.assert_allclose(result.values, 0.20430831, rtol=1e-7)


def test_non_uniform_weights_are_normalised_by_their_sum():
    fcst = xr.DataArray([0.2, 0.6, 0.9], dims=["time"])
    obs = xr.DataArray([0, 0, 1], dims=["time"])
    weights = xr.DataArray([1.0, 2.0, 5.0], dims=["time"])
    result = brier_score(fcst, obs, weights=weights)
    # (1*0.04 + 2*0.36 + 5*0.01) / (1 + 2 + 5) = 0.81 / 8 = 0.10125
    np.testing.assert_allclose(result.values, 0.10125)


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([0.2, 0.6, 0.9], dims=["time"])
    obs = xr.DataArray([0, 0, 1], dims=["time"])
    weights = xr.DataArray([1.0, 0.0, 1.0], dims=["time"])
    result = brier_score(fcst, obs, weights=weights)
    # (0.04 + 0.01) / 2 = 0.025
    np.testing.assert_allclose(result.values, 0.025)


def test_fractional_obs_allowed_without_argument_checks():
    fcst = xr.DataArray([0.2, 0.9], dims=["time"])
    obs = xr.DataArray([0.5, 0.4], dims=["time"])
    result = brier_score(fcst, obs, check_args=False)
    # ((0.2 - 0.5)^2 + (0.9 - 0.4)^2) / 2 = (0.09 + 0.25) / 2 = 0.17
    np.testing.assert_allclose(result.values, 0.17)


@pytest.mark.parametrize("bad_value", [-0.1, 1.1])
def test_forecast_outside_unit_interval_raises(bad_value):
    fcst = xr.DataArray([0.5, bad_value], dims=["time"])
    obs = xr.DataArray([0, 1], dims=["time"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


@pytest.mark.parametrize("bad_value", [-1.0, 0.5, 2.0])
def test_non_binary_obs_raises(bad_value):
    fcst = xr.DataArray([0.5, 0.5], dims=["time"])
    obs = xr.DataArray([0.0, bad_value], dims=["time"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


def test_nan_is_accepted_by_argument_checks():
    fcst = xr.DataArray([0.2, np.nan, 0.7], dims=["time"])
    obs = xr.DataArray([0.0, 1.0, np.nan], dims=["time"])
    result = brier_score(fcst, obs, preserve_dims="all")
    # (0.2 - 0)^2 = 0.04; a pair with a missing member has no defined error
    np.testing.assert_allclose(result.values, [0.04, np.nan, np.nan])


# LOOKS WRONG: `preserve_dims='all'` is said to give the "absolute error at each point", I would expect the squared error (f - o)^2, because the documented equation with n = 1 and the Brier score are quadratic.
# LOOKS WRONG: Brier (1950) is cited for (1/n) sum (f - o)^2, I would expect it to be described as the binary "half Brier score", because Brier's original definition also sums over every category and so is twice this value (range 0 to 2) for two categories.

# NOT SETTLED: how a missing forecast or observation affects an averaged score, so should the NaN pair be dropped from the mean (and its weight from the denominator) or make the result NaN?
