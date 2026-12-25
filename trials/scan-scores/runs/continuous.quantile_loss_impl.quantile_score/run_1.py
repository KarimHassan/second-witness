import numpy as np
import pytest
import xarray as xr

from scores.continuous.quantile_loss_impl import quantile_score


def _da(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["station", "time"],
        coords={"station": ["a", "b"], "time": [0, 1, 2]},
    )


def _fcst():
    return _da([[1, 5, 3], [10, 0, 7]])


def _obs():
    return _da([[4, 2, 3], [6, 8, 7]])


# x = fcst - obs = [[-3, 3, 0], [4, -8, 0]]


def test_pointwise_scores_alpha_high():
    result = quantile_score(_fcst(), _obs(), alpha=0.9, preserve_dims="all")
    # [0.9*3, 0.1*3, 0], [0.1*4, 0.9*8, 0]
    expected = [[2.7, 0.3, 0.0], [0.4, 7.2, 0.0]]
    np.testing.assert_allclose(result.transpose("station", "time").values, expected)


def test_pointwise_scores_alpha_low():
    result = quantile_score(_fcst(), _obs(), alpha=0.2, preserve_dims="all")
    # [0.2*3, 0.8*3, 0], [0.8*4, 0.2*8, 0]
    expected = [[0.6, 2.4, 0.0], [3.2, 1.6, 0.0]]
    np.testing.assert_allclose(result.transpose("station", "time").values, expected)


def test_default_reduces_all_dims():
    result = quantile_score(_fcst(), _obs(), alpha=0.9)
    assert result.dims == ()
    # (2.7 + 0.3 + 0 + 0.4 + 7.2 + 0) / 6 = 10.6 / 6
    np.testing.assert_allclose(result.values, 10.6 / 6)


def test_reduce_dims_all():
    result = quantile_score(_fcst(), _obs(), alpha=0.2, reduce_dims="all")
    assert result.dims == ()
    # (0.6 + 2.4 + 0 + 3.2 + 1.6 + 0) / 6 = 7.8 / 6 = 1.3
    np.testing.assert_allclose(result.values, 1.3)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_mean_over_time(kwargs):
    result = quantile_score(_fcst(), _obs(), alpha=0.9, **kwargs)
    assert result.dims == ("station",)
    # a: (2.7 + 0.3 + 0) / 3 = 1.0; b: (0.4 + 7.2 + 0) / 3 = 7.6 / 3
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [1.0, 7.6 / 3])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": ["station"]}, {"preserve_dims": ["time"]}])
def test_mean_over_station(kwargs):
    result = quantile_score(_fcst(), _obs(), alpha=0.9, **kwargs)
    assert result.dims == ("time",)
    # (2.7 + 0.4) / 2 = 1.55; (0.3 + 7.2) / 2 = 3.75; (0 + 0) / 2 = 0
    np.testing.assert_allclose(result.sel(time=[0, 1, 2]).values, [1.55, 3.75, 0.0])


def test_perfect_forecast_scores_zero():
    result = quantile_score(_obs(), _obs(), alpha=0.3)
    # x = 0 everywhere, so alpha * 0 = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_median_is_half_mean_absolute_error():
    result = quantile_score(_fcst(), _obs(), alpha=0.5)
    # 0.5 * (3 + 3 + 0 + 4 + 8 + 0) / 6 = 0.5 * 3 = 1.5
    np.testing.assert_allclose(result.values, 1.5)


@pytest.mark.parametrize(
    "forecast, expected",
    [
        # x = [2, 1, 0, -1, -2]: (0.3*3 + 0.7*3) / 5 = 0.6
        (3.0, 0.6),
        # x = [3, 2, 1, 0, -1]: (0.3*6 + 0.7*1) / 5 = 0.5 (minimum at the 0.7-quantile)
        (4.0, 0.5),
        # x = [4, 3, 2, 1, 0]: (0.3*10) / 5 = 0.6
        (5.0, 0.6),
    ],
)
def test_score_around_empirical_quantile(forecast, expected):
    obs = xr.DataArray([1.0, 2.0, 3.0, 4.0, 5.0], dims=["time"])
    fcst = xr.full_like(obs, forecast)
    result = quantile_score(fcst, obs, alpha=0.7)
    np.testing.assert_allclose(result.values, expected)


def test_weights_along_one_dim():
    weights = xr.DataArray([1.0, 2.0, 3.0], dims=["time"], coords={"time": [0, 1, 2]})
    result = quantile_score(_fcst(), _obs(), alpha=0.9, weights=weights, preserve_dims="station")
    # a: (1*2.7 + 2*0.3 + 3*0) / 6 = 3.3 / 6; b: (1*0.4 + 2*7.2 + 3*0) / 6 = 14.8 / 6
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [3.3 / 6, 14.8 / 6])


def test_weights_all_dims_reduced():
    weights = _da([[1, 0, 0], [0, 3, 0]])
    result = quantile_score(_fcst(), _obs(), alpha=0.9, weights=weights)
    # (1*2.7 + 3*7.2) / (1 + 3) = 24.3 / 4 = 6.075
    np.testing.assert_allclose(result.values, 6.075)


def _example():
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


def test_documented_example_overall():
    fcst, obs = _example()
    result = quantile_score(fcst, obs, alpha=0.5)
    # sum |x| = 2.0 (day 1) + 1.9 (day 2); 0.5 * 3.9 / 12 = 0.1625
    np.testing.assert_allclose(result.values, 0.1625)


def test_documented_example_preserve_time():
    fcst, obs = _example()
    result = quantile_score(fcst, obs, alpha=0.5, preserve_dims=["time"])
    assert result.dims == ("time",)
    # 0.5 * 2.0 / 6 = 1/6; 0.5 * 1.9 / 6 = 0.95 / 6
    np.testing.assert_allclose(result.values, [1.0 / 6, 0.95 / 6])


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_interval_raises(alpha):
    with pytest.raises(ValueError):
        quantile_score(_fcst(), _obs(), alpha=alpha)


def test_reduce_and_preserve_together_raises():
    with pytest.raises(Exception):
        quantile_score(_fcst(), _obs(), alpha=0.5, reduce_dims="time", preserve_dims="station")


# LOOKS WRONG: the Returns section refers to dimensions "specified in `dims`" and to `dims` being `None`, I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.

# NOT SETTLED: handling of NaN in fcst or obs is not stated; should missing pairs be skipped in the mean or should NaN propagate to the result?
