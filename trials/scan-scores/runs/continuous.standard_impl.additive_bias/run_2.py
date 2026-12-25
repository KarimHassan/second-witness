import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import additive_bias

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


# fcst - obs:
# day 1: [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]]
# day 2: [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]]


def _check(result, expected):
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-12)


def test_mean_over_all_dimensions():
    result = additive_bias(_fcst(), _obs())
    assert result.dims == ()
    # (day 1 sum 1.0 + day 2 sum -1.1) / 12 = -0.1 / 12
    _check(result, -0.1 / 12)


@pytest.mark.parametrize("fcst_value, obs_value, expected", [(5.0, 2.0, 3.0), (2.0, 5.0, -3.0)])
def test_sign_is_forecast_minus_observation(fcst_value, obs_value, expected):
    fcst = xr.DataArray([fcst_value, fcst_value], dims=["x"])
    obs = xr.DataArray([obs_value, obs_value], dims=["x"])
    # fcst - obs = 5 - 2 = 3, or 2 - 5 = -3
    _check(additive_bias(fcst, obs), expected)


def test_opposite_errors_cancel():
    fcst = xr.DataArray([3.0, 1.0], dims=["x"])
    obs = xr.DataArray([1.0, 3.0], dims=["x"])
    # (2 + -2) / 2 = 0
    _check(additive_bias(fcst, obs), 0.0)


def test_preserve_time():
    result = additive_bias(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    # day 1: 1.0 / 6; day 2: -1.1 / 6
    _check(result, [1.0 / 6, -1.1 / 6])


def test_reduce_time_and_lon():
    result = additive_bias(_fcst(), _obs(), reduce_dims=["time", "lon"])
    assert result.dims == ("lat",)
    # lat -35: (0.3 - 0.1 - 0.5 - 0.5) / 4 = -0.8 / 4
    # lat -30: (-0.3 + 0.6 - 0.3 + 0.1) / 4 = 0.1 / 4
    # lat -25: (0.6 - 0.1 - 0.2 + 0.3) / 4 = 0.6 / 4
    _check(result, [-0.2, 0.025, 0.15])


def test_reduce_dims_as_string():
    result = additive_bias(_fcst(), _obs(), reduce_dims="time")
    # each cell: (day 1 error + day 2 error) / 2
    expected = [
        [-0.1, -0.3],  # (0.3-0.5)/2, (-0.1-0.5)/2
        [-0.3, 0.35],  # (-0.3-0.3)/2, (0.6+0.1)/2
        [0.2, 0.1],  # (0.6-0.2)/2, (-0.1+0.3)/2
    ]
    _check(result.transpose("lat", "lon"), expected)


def test_preserve_all_gives_pointwise_errors():
    result = additive_bias(_fcst(), _obs(), preserve_dims="all")
    # fcst - obs at every point
    expected = [
        [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
        [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
    ]
    _check(result.transpose("time", "lat", "lon"), expected)


def test_latitude_weights():
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    result = additive_bias(_fcst(), _obs(), weights=weights)
    # sum(w * lat error sum) / (4 * sum(w))
    # = (-0.8*0.8191520 + 0.1*0.8660254 + 0.6*0.9063078) / (4*2.5914852)
    # = -0.0249344 / 10.3659409 = -0.00240542
    np.testing.assert_allclose(result.values, -0.00240542, rtol=0, atol=1e-8)


def test_weighted_mean_with_zero_weight():
    fcst = xr.DataArray([2.0, 5.0, 100.0], dims=["x"])
    obs = xr.DataArray([1.0, 2.0, 0.0], dims=["x"])
    weights = xr.DataArray([1.0, 3.0, 0.0], dims=["x"])
    # (1*1 + 3*3 + 0*100) / (1 + 3 + 0) = 10 / 4
    _check(additive_bias(fcst, obs, weights=weights), 2.5)


def test_weights_with_preserved_dimension():
    weights = xr.DataArray([1.0, 3.0], coords={"lon": LONS}, dims=["lon"])
    result = additive_bias(_fcst(), _obs(), preserve_dims="time", weights=weights)
    # day 1: lon sums 0.6, 0.4 -> (1*0.6 + 3*0.4) / (3*(1+3)) = 1.8 / 12
    # day 2: lon sums -1.0, -0.1 -> (1*-1.0 + 3*-0.1) / 12 = -1.3 / 12
    _check(result, [1.8 / 12, -1.3 / 12])


def test_broadcasts_observation():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 6.0]], dims=["member", "x"])
    obs = xr.DataArray([1.0, 3.0], dims=["x"])
    result = additive_bias(fcst, obs, preserve_dims="member")
    # member 0: (0 + -1) / 2 = -0.5; member 1: (2 + 3) / 2 = 2.5
    _check(result, [-0.5, 2.5])


def test_dataset_inputs():
    fcst = xr.Dataset({"a": ("x", [2.0, 4.0]), "b": ("x", [1.0, 1.0])})
    obs = xr.Dataset({"a": ("x", [1.0, 1.0]), "b": ("x", [4.0, 6.0])})
    result = additive_bias(fcst, obs)
    # a: (1 + 3) / 2 = 2; b: (-3 + -5) / 2 = -4
    _check(result["a"], 2.0)
    _check(result["b"], -4.0)


def test_inputs_are_not_modified():
    fcst, obs = _fcst(), _obs()
    additive_bias(fcst, obs)
    xr.testing.assert_identical(fcst, _fcst())
    xr.testing.assert_identical(obs, _obs())


# NOT SETTLED: the documentation does not say how NaN in fcst or obs is treated. Should missing pairs be skipped in the mean, or should NaN propagate to the result?
