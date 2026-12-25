import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import multiplicative_bias


def _fcst():
    return xr.DataArray(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 9.0]],
        dims=["x", "y"],
        coords={"x": [0, 1], "y": [10, 20, 30]},
    )


def _obs():
    return xr.DataArray(
        [[2.0, 2.0, 2.0], [1.0, 4.0, 8.0]],
        dims=["x", "y"],
        coords={"x": [0, 1], "y": [10, 20, 30]},
    )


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


def test_reduces_all_dims_as_ratio_of_means():
    result = multiplicative_bias(_fcst(), _obs())
    assert result.dims == ()
    # mean f = (1+2+3+4+5+9)/6 = 24/6; mean o = (2+2+2+1+4+8)/6 = 19/6; ratio = 24/19
    np.testing.assert_allclose(result.values, 24 / 19)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "y"}, {"reduce_dims": ["y"]}, {"preserve_dims": ["x"]}])
def test_reduce_over_y(kwargs):
    result = multiplicative_bias(_fcst(), _obs(), **kwargs)
    assert result.dims == ("x",)
    np.testing.assert_array_equal(result["x"].values, [0, 1])
    # x=0: (1+2+3)/(2+2+2) = 6/6; x=1: (4+5+9)/(1+4+8) = 18/13
    np.testing.assert_allclose(result.values, [1.0, 18 / 13])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": ["x"]}, {"preserve_dims": "y"}])
def test_reduce_over_x(kwargs):
    result = multiplicative_bias(_fcst(), _obs(), **kwargs)
    assert result.dims == ("y",)
    # (1+4)/(2+1) = 5/3; (2+5)/(2+4) = 7/6; (3+9)/(2+8) = 12/10
    np.testing.assert_allclose(result.values, [5 / 3, 7 / 6, 1.2])


def test_preserve_all_gives_pointwise_ratio():
    result = multiplicative_bias(_fcst(), _obs(), preserve_dims="all")
    # 1/2, 2/2, 3/2; 4/1, 5/4, 9/8
    expected = [[0.5, 1.0, 1.5], [4.0, 1.25, 1.125]]
    np.testing.assert_allclose(result.transpose("x", "y").values, expected)


def test_perfect_forecast_is_one():
    result = multiplicative_bias(_obs(), _obs())
    # mean o / mean o = 1
    np.testing.assert_allclose(result.values, 1.0)


def test_scaled_forecast_returns_scale_factor():
    result = multiplicative_bias(2.5 * _obs(), _obs())
    # mean(2.5 o) / mean(o) = 2.5
    np.testing.assert_allclose(result.values, 2.5)


def test_zero_forecast_is_zero():
    result = multiplicative_bias(0 * _fcst(), _obs())
    # 0 / (19/6) = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_positive_forecast_with_zero_observed_mean_is_inf():
    result = multiplicative_bias(_fcst(), 0 * _obs())
    # (24/6) / 0 = inf, as documented
    assert np.isposinf(result.values)


def test_individual_zero_observation_does_not_give_inf():
    fcst = xr.DataArray([1.0, 3.0], dims=["x"])
    obs = xr.DataArray([0.0, 2.0], dims=["x"])
    result = multiplicative_bias(fcst, obs)
    # ((1+3)/2) / ((0+2)/2) = 2/1 = 2
    np.testing.assert_allclose(result.values, 2.0)


def test_one_dimensional_weights():
    weights = xr.DataArray([1.0, 2.0, 0.0], dims=["y"], coords={"y": [10, 20, 30]})
    result = multiplicative_bias(_fcst(), _obs(), reduce_dims="y", weights=weights)
    # x=0: (1*1+2*2+0*3)/(1*2+2*2+0*2) = 5/6
    # x=1: (1*4+2*5+0*9)/(1*1+2*4+0*8) = 14/9
    np.testing.assert_allclose(result.values, [5 / 6, 14 / 9])


def test_one_dimensional_weights_broadcast_over_all_dims():
    weights = xr.DataArray([1.0, 2.0, 0.0], dims=["y"], coords={"y": [10, 20, 30]})
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # weighted f sum = 5+14 = 19; weighted o sum = 6+9 = 15; same total weight cancels
    np.testing.assert_allclose(result.values, 19 / 15)


def test_two_dimensional_weights():
    weights = xr.DataArray(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
        dims=["x", "y"],
        coords={"x": [0, 1], "y": [10, 20, 30]},
    )
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # (1*1 + 2*9) / (1*2 + 2*8) = 19/18
    np.testing.assert_allclose(result.values, 19 / 18)


def test_constant_weights_do_not_change_result():
    weights = xr.full_like(_fcst(), 7.0)
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # (7*24)/(7*19) = 24/19
    np.testing.assert_allclose(result.values, 24 / 19)


def test_documented_example_all_dims():
    fcst, obs = _example()
    result = multiplicative_bias(fcst, obs)
    # sum f = 13.3 + 14.2 = 27.5; sum o = 12.3 + 15.3 = 27.6
    np.testing.assert_allclose(result.values, 27.5 / 27.6)


def test_documented_example_preserve_time():
    fcst, obs = _example()
    result = multiplicative_bias(fcst, obs, preserve_dims=["time"])
    assert result.dims == ("time",)
    # day 1: 13.3/12.3; day 2: 14.2/15.3
    np.testing.assert_allclose(result.values, [13.3 / 12.3, 14.2 / 15.3])


def test_documented_example_latitude_weights():
    fcst, obs = _example()
    lats = [-35, -30, -25]
    weights = xr.DataArray(np.cos(np.deg2rad(lats)), coords={"lat": lats}, dims=["lat"])
    result = multiplicative_bias(fcst, obs, weights=weights)
    # per-latitude sums: f = 4.4, 9.3, 13.8; o = 5.2, 9.2, 13.2
    # weights cos(35), cos(30), cos(25) = 0.819152, 0.866025, 0.906308
    # num = 24.165353; den = 24.190287; ratio = 0.998969
    np.testing.assert_allclose(result.values, 0.99896924, rtol=1e-7)


def test_dataset_inputs():
    fcst = xr.Dataset({"a": _fcst(), "b": 2 * _fcst()})
    obs = xr.Dataset({"a": _obs(), "b": _obs()})
    result = multiplicative_bias(fcst, obs)
    # a: 24/19; b: 48/19
    np.testing.assert_allclose(result["a"].values, 24 / 19)
    np.testing.assert_allclose(result["b"].values, 48 / 19)


# LOOKS WRONG: "Will return a np.inf where the mean of obs is 0", I would expect this only for a positive forecast mean, because under the equation 0/0 is undefined (normally NaN) and a negative numerator gives -inf.

# NOT SETTLED: When fcst or obs has NaN at only some points, should both means use only the pairs where both are present, or should each mean skip only its own NaNs?
