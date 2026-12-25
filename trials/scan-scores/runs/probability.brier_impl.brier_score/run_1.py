import numpy as np
import pytest
import xarray as xr

from scores.probability.brier_impl import brier_score


def _example():
    coords = {"lat": [33, 45], "lon": [-30, 30]}
    fcst = xr.DataArray([[0.3, 0.5], [0.7, 1.0]], coords=coords, dims=["lat", "lon"])
    obs = xr.DataArray([[0, 1], [0, 1]], coords=coords, dims=["lat", "lon"])
    return fcst, obs


def _check(result, expected, dims):
    assert set(result.dims) == set(dims)
    if dims:
        result = result.transpose(*dims)
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-12)


def test_reduces_all_dimensions_by_default():
    fcst, obs = _example()
    # (0.3^2 + 0.5^2 + 0.7^2 + 0^2) / 4 = (0.09 + 0.25 + 0.49 + 0) / 4 = 0.2075
    _check(brier_score(fcst, obs), 0.2075, [])


def test_preserve_lon():
    fcst, obs = _example()
    # lon -30: (0.09 + 0.49) / 2 = 0.29; lon 30: (0.25 + 0) / 2 = 0.125
    result = brier_score(fcst, obs, preserve_dims=["lon"])
    _check(result, [0.29, 0.125], ["lon"])
    np.testing.assert_array_equal(result["lon"].values, [-30, 30])


def test_reduce_lon():
    fcst, obs = _example()
    # lat 33: (0.09 + 0.25) / 2 = 0.17; lat 45: (0.49 + 0) / 2 = 0.245
    result = brier_score(fcst, obs, reduce_dims=["lon"])
    _check(result, [0.17, 0.245], ["lat"])
    np.testing.assert_array_equal(result["lat"].values, [33, 45])


def test_preserve_all_gives_pointwise_squared_error():
    fcst, obs = _example()
    # (fcst - obs)^2 at each point, from the documented equation with n = 1
    expected = [[0.09, 0.25], [0.49, 0.0]]
    _check(brier_score(fcst, obs, preserve_dims="all"), expected, ["lat", "lon"])


def test_latitude_weighted_example():
    fcst, obs = _example()
    lats = [33, 45]
    weights = xr.DataArray(np.cos(np.deg2rad(lats)), coords={"lat": lats}, dims=["lat"])
    # (cos33 * 0.17 + cos45 * 0.245) / (cos33 + cos45)
    # = (0.838670568 * 0.17 + 0.707106781 * 0.245) / 1.545777349 = 0.20430831
    _check(brier_score(fcst, obs, weights=weights), 0.20430831, [])


def test_weighted_mean_is_normalised_by_sum_of_weights():
    fcst = xr.DataArray([0.2, 0.6, 0.9], dims=["time"])
    obs = xr.DataArray([0, 1, 0], dims=["time"])
    weights = xr.DataArray([1.0, 3.0, 0.0], dims=["time"])
    # (1 * 0.04 + 3 * 0.16 + 0 * 0.81) / (1 + 3 + 0) = 0.52 / 4 = 0.13
    _check(brier_score(fcst, obs, weights=weights), 0.13, [])


def test_three_dimensions_preserve_one():
    fcst = xr.DataArray(
        [[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]],
        dims=["time", "x", "y"],
    )
    obs = xr.zeros_like(fcst)
    # time 0: (0.01 + 0.04 + 0.09 + 0.16) / 4 = 0.075
    # time 1: (0.25 + 0.36 + 0.49 + 0.64) / 4 = 0.435
    _check(brier_score(fcst, obs, preserve_dims=["time"]), [0.075, 0.435], ["time"])


def test_perfect_forecast_scores_zero():
    obs = xr.DataArray([0.0, 1.0, 1.0, 0.0], dims=["time"])
    # every difference is 0
    _check(brier_score(obs.copy(), obs), 0.0, [])


def test_completely_wrong_forecast_scores_one():
    fcst = xr.DataArray([1.0, 0.0], dims=["time"])
    obs = xr.DataArray([0.0, 1.0], dims=["time"])
    # (1^2 + (-1)^2) / 2 = 1
    _check(brier_score(fcst, obs), 1.0, [])


@pytest.mark.parametrize("bad_value", [-0.1, 1.1])
def test_forecast_outside_unit_interval_raises(bad_value):
    fcst = xr.DataArray([0.5, bad_value], dims=["time"])
    obs = xr.DataArray([0, 1], dims=["time"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


@pytest.mark.parametrize("bad_value", [0.5, 2.0, -1.0])
def test_non_binary_observation_raises(bad_value):
    fcst = xr.DataArray([0.5, 0.5], dims=["time"])
    obs = xr.DataArray([0.0, bad_value], dims=["time"])
    with pytest.raises(ValueError):
        brier_score(fcst, obs)


def test_fractional_observations_allowed_without_checks():
    fcst = xr.DataArray([0.8, 0.1], dims=["time"])
    obs = xr.DataArray([0.5, 0.3], dims=["time"])
    # (0.3^2 + (-0.2)^2) / 2 = (0.09 + 0.04) / 2 = 0.065
    _check(brier_score(fcst, obs, check_args=False), 0.065, [])


def test_inputs_are_not_modified():
    fcst, obs = _example()
    fcst_before, obs_before = fcst.copy(deep=True), obs.copy(deep=True)
    brier_score(fcst, obs)
    xr.testing.assert_identical(fcst, fcst_before)
    xr.testing.assert_identical(obs, obs_before)


# LOOKS WRONG: with preserve_dims='all' "the errors will be the absolute error at each point", I would expect the squared error, because the documented equation is (forecast - observed)^2.
# LOOKS WRONG: the equation is cited to Brier (1950), but that paper sums squared errors over all categories, so I would expect twice this value for binary events (range 0 to 2) or a note that this is the half Brier score.

# NOT SETTLED: the treatment of NaN in fcst or obs is not stated, so should such pairs be left out of the mean or make the result NaN?
