import numpy as np
import pytest
import xarray as xr

from scores.continuous.quantile_loss_impl import quantile_score

DIMS = ["station", "time"]
COORDS = {"station": [101, 102], "time": [0, 1, 2]}


def _da(values, dims=DIMS):
    return xr.DataArray(np.array(values, dtype=float), dims=dims, coords={d: COORDS[d] for d in dims})


def _fcst():
    return _da([[1, 5, 3], [10, 0, 4]])


def _obs():
    # fcst - obs = [[-2, 3, 0], [6, -2, -4]]
    return _da([[3, 2, 3], [4, 2, 8]])


def _example_data():
    coords = {"time": ["2024-01-01", "2024-01-02"], "lat": [-35, -30, -25], "lon": [140, 150]}
    dims = ["time", "lat", "lon"]
    obs = xr.DataArray(
        [[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]],
        coords=coords,
        dims=dims,
    )
    fcst = xr.DataArray(
        [[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]],
        coords=coords,
        dims=dims,
    )
    return fcst, obs


@pytest.mark.parametrize(
    "fcst, obs, alpha, expected",
    [
        (2.0, 5.0, 0.9, 2.7),  # x = -3: 0.9 * 3
        (5.0, 2.0, 0.9, 0.3),  # x = 3: (1 - 0.9) * 3
        (2.0, 5.0, 0.1, 0.3),  # x = -3: 0.1 * 3
        (5.0, 2.0, 0.1, 2.7),  # x = 3: (1 - 0.1) * 3
        (-7.0, -3.0, 0.75, 3.0),  # x = -4: 0.75 * 4
        (-3.0, -7.0, 0.75, 1.0),  # x = 4: 0.25 * 4
        (4.0, 4.0, 0.3, 0.0),  # x = 0: 0.3 * 0
    ],
)
def test_single_point(fcst, obs, alpha, expected):
    result = quantile_score(xr.DataArray([fcst], dims=["i"]), xr.DataArray([obs], dims=["i"]), alpha)
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "alpha, expected",
    [
        (0.9, 1.35),  # (1.8 + 0.3 + 0 + 0.6 + 1.8 + 3.6) / 6 = 8.1 / 6
        (0.2, 8.8 / 6),  # (0.4 + 2.4 + 0 + 4.8 + 0.4 + 0.8) / 6
        (0.5, 17 / 12),  # 0.5 * (2 + 3 + 0 + 6 + 2 + 4) / 6
    ],
)
def test_default_reduces_all_dims(alpha, expected):
    result = quantile_score(_fcst(), _obs(), alpha)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


def test_preserve_all_gives_pointwise_scores():
    result = quantile_score(_fcst(), _obs(), 0.9, preserve_dims="all")
    # under-forecasts: 0.9 * |x|; over-forecasts: 0.1 * x
    expected = [[1.8, 0.3, 0.0], [0.6, 1.8, 3.6]]
    np.testing.assert_allclose(result.transpose(*DIMS).values, expected)


def test_reduce_all_string():
    result = quantile_score(_fcst(), _obs(), 0.9, reduce_dims="all")
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 1.35)  # 8.1 / 6


@pytest.mark.parametrize("kwargs", [{"reduce_dims": ["time"]}, {"preserve_dims": ["station"]}])
def test_mean_over_time(kwargs):
    result = quantile_score(_fcst(), _obs(), 0.9, **kwargs)
    assert result.dims == ("station",)
    # (1.8 + 0.3 + 0) / 3 = 0.7; (0.6 + 1.8 + 3.6) / 3 = 2.0
    np.testing.assert_allclose(result.values, [0.7, 2.0])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": ["station"]}, {"preserve_dims": ["time"]}])
def test_mean_over_station(kwargs):
    result = quantile_score(_fcst(), _obs(), 0.9, **kwargs)
    assert result.dims == ("time",)
    # (1.8 + 0.6) / 2, (0.3 + 1.8) / 2, (0 + 3.6) / 2
    np.testing.assert_allclose(result.values, [1.2, 1.05, 1.8])


def test_both_reduce_and_preserve_is_rejected():
    with pytest.raises(Exception):
        quantile_score(_fcst(), _obs(), 0.5, reduce_dims=["time"], preserve_dims=["station"])


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_interval_raises(alpha):
    with pytest.raises(ValueError):
        quantile_score(_fcst(), _obs(), alpha)


def test_weights_give_weighted_mean_per_station():
    weights = _da([1, 2, 3], dims=["time"])
    result = quantile_score(_fcst(), _obs(), 0.9, preserve_dims=["station"], weights=weights)
    # (1*1.8 + 2*0.3 + 3*0) / 6 = 0.4; (1*0.6 + 2*1.8 + 3*3.6) / 6 = 2.5
    np.testing.assert_allclose(result.values, [0.4, 2.5])


def test_weights_broadcast_when_reducing_all():
    weights = _da([1, 2, 3], dims=["time"])
    result = quantile_score(_fcst(), _obs(), 0.9, weights=weights)
    # (2.4 + 15.0) / (2 * 6) = 1.45
    np.testing.assert_allclose(result.values, 1.45)


def test_weights_along_station():
    weights = _da([3, 1], dims=["station"])
    result = quantile_score(_fcst(), _obs(), 0.9, preserve_dims=["time"], weights=weights)
    # (3*1.8 + 0.6) / 4, (3*0.3 + 1.8) / 4, (3*0 + 3.6) / 4
    np.testing.assert_allclose(result.values, [1.5, 0.675, 0.9])


def test_obs_broadcasts_against_forecast():
    obs = _da([3, 2, 3], dims=["time"])
    result = quantile_score(_fcst(), obs, 0.9)
    # x = [[-2, 3, 0], [7, -2, 1]]
    # (1.8 + 0.3 + 0 + 0.7 + 1.8 + 0.1) / 6 = 4.7 / 6
    np.testing.assert_allclose(result.values, 4.7 / 6)


def test_dataset_inputs_scored_per_variable():
    fcst = xr.Dataset({"a": _fcst(), "b": _obs()})
    obs = xr.Dataset({"a": _obs(), "b": _fcst()})
    result = quantile_score(fcst, obs, 0.9)
    np.testing.assert_allclose(result["a"].values, 1.35)  # 8.1 / 6
    # x reversed: (0.2 + 2.7 + 0 + 5.4 + 0.2 + 0.4) / 6 = 8.9 / 6
    np.testing.assert_allclose(result["b"].values, 8.9 / 6)


@pytest.mark.parametrize(
    "forecast, expected",
    [
        (8.0, 0.55),  # (0.9*(1+2) + 0.1*(1+...+7)) / 10
        (9.0, 0.45),  # (0.9*1 + 0.1*(1+...+8)) / 10
        (10.0, 0.45),  # 0.1*(0+1+...+9) / 10
        (11.0, 0.55),  # 0.1*(1+2+...+10) / 10
    ],
)
def test_score_is_minimised_at_the_target_quantile(forecast, expected):
    obs = xr.DataArray(np.arange(1.0, 11.0), dims=["i"])
    fcst = xr.full_like(obs, forecast)
    np.testing.assert_allclose(quantile_score(fcst, obs, 0.9).values, expected)


def test_documented_example_overall():
    fcst, obs = _example_data()
    # 0.5 * (2.0 + 1.9) / 12 = 0.1625
    np.testing.assert_allclose(quantile_score(fcst, obs, alpha=0.5).values, 0.1625)


def test_documented_example_preserve_time():
    fcst, obs = _example_data()
    result = quantile_score(fcst, obs, alpha=0.5, preserve_dims=["time"])
    assert result.dims == ("time",)
    # 0.5 * 2.0 / 6, 0.5 * 1.9 / 6
    np.testing.assert_allclose(result.values, [1.0 / 6, 0.95 / 6])


# LOOKS WRONG: Returns refers to `dims` ("If `dims` is `None`"), I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.

# NOT SETTLED: Missing (NaN) values in fcst or obs: should they be skipped when averaging, or make the affected mean NaN?
