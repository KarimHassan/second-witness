import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import multiplicative_bias

LATS = [-35, -30, -25]


def _da(values, dims=("t", "x")):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def _fcst():
    return _da([[2, 4, 6], [1, 3, 11]])


def _obs():
    return _da([[1, 2, 3], [4, 5, 5]])


def _example():
    coords = {"time": ["2024-01-01", "2024-01-02"], "lat": LATS, "lon": [140, 150]}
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


def test_ratio_of_means_over_all_dims():
    result = multiplicative_bias(_fcst(), _obs())
    # (2+4+6+1+3+11)/6 divided by (1+2+3+4+5+5)/6 = 27/20
    np.testing.assert_allclose(result.values, 27 / 20)
    assert result.dims == ()


def test_perfect_forecast_is_one():
    result = multiplicative_bias(_obs(), _obs())
    # 20/20 = 1
    np.testing.assert_allclose(result.values, 1.0)


def test_constant_factor_forecast():
    result = multiplicative_bias(_obs() * 2.5, _obs())
    # (2.5*20)/20 = 2.5
    np.testing.assert_allclose(result.values, 2.5)


def test_zero_forecast_is_zero():
    result = multiplicative_bias(_obs() * 0, _obs())
    # 0/20 = 0
    np.testing.assert_allclose(result.values, 0.0)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["t"]}, {"reduce_dims": ["x"]}, {"reduce_dims": "x"}])
def test_reduce_over_x(kwargs):
    result = multiplicative_bias(_fcst(), _obs(), **kwargs)
    assert result.dims == ("t",)
    # t0: 12/6 = 2; t1: 15/14
    np.testing.assert_allclose(result.values, [2.0, 15 / 14])


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["x"]}, {"reduce_dims": ["t"]}])
def test_reduce_over_t(kwargs):
    result = multiplicative_bias(_fcst(), _obs(), **kwargs)
    assert result.dims == ("x",)
    # x0: (2+1)/(1+4) = 0.6; x1: (4+3)/(2+5) = 1; x2: (6+11)/(3+5) = 2.125
    np.testing.assert_allclose(result.values, [0.6, 1.0, 2.125])


def test_preserve_all_gives_pointwise_ratio():
    result = multiplicative_bias(_fcst(), _obs(), preserve_dims="all")
    # 2/1, 4/2, 6/3; 1/4, 3/5, 11/5
    expected = _da([[2.0, 2.0, 2.0], [0.25, 0.6, 2.2]])
    xr.testing.assert_allclose(result.transpose("t", "x"), expected)


def test_one_dimensional_weights():
    weights = _da([1, 2, 3], dims=("x",))
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # fcst: (2+8+18)+(1+6+33) = 68; obs: (1+4+9)+(4+10+15) = 43
    np.testing.assert_allclose(result.values, 68 / 43)


def test_weights_with_preserved_dim():
    weights = _da([1, 2, 3], dims=("x",))
    result = multiplicative_bias(_fcst(), _obs(), weights=weights, preserve_dims=["t"])
    # t0: 28/14 = 2; t1: 40/29
    np.testing.assert_allclose(result.values, [2.0, 40 / 29])


def test_two_dimensional_weights_with_zeros():
    weights = _da([[1, 0, 0], [0, 0, 1]])
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # (2+11)/(1+5) = 13/6
    np.testing.assert_allclose(result.values, 13 / 6)


def test_scaling_weights_does_not_change_result():
    weights = _da([10, 20, 30], dims=("x",))
    result = multiplicative_bias(_fcst(), _obs(), weights=weights)
    # weights are 10 times [1, 2, 3]: 680/430 = 68/43
    np.testing.assert_allclose(result.values, 68 / 43)


def test_zero_mean_obs_gives_inf():
    fcst = _da([1, 3], dims=("x",))
    obs = _da([0, 0], dims=("x",))
    result = multiplicative_bias(fcst, obs)
    # mean fcst = 2, mean obs = 0; documented result is inf
    assert np.isposinf(result.values)


def test_zero_obs_point_with_nonzero_mean_is_finite():
    fcst = _da([1, 3], dims=("x",))
    obs = _da([0, 2], dims=("x",))
    result = multiplicative_bias(fcst, obs)
    # (1+3)/(0+2) = 2
    np.testing.assert_allclose(result.values, 2.0)


def test_dataset_input():
    fcst = xr.Dataset({"a": _fcst(), "b": _obs()})
    obs = xr.Dataset({"a": _obs(), "b": _obs()})
    result = multiplicative_bias(fcst, obs)
    # a: 27/20; b: 20/20
    np.testing.assert_allclose(result["a"].values, 1.35)
    np.testing.assert_allclose(result["b"].values, 1.0)


def test_documented_example_all_dims():
    fcst, obs = _example()
    result = multiplicative_bias(fcst, obs)
    # fcst sum = 13.3+14.2 = 27.5; obs sum = 12.3+15.3 = 27.6
    np.testing.assert_allclose(result.values, 27.5 / 27.6)


def test_documented_example_preserve_time():
    fcst, obs = _example()
    result = multiplicative_bias(fcst, obs, preserve_dims=["time"])
    # 13.3/12.3 and 14.2/15.3
    np.testing.assert_allclose(result.values, [13.3 / 12.3, 14.2 / 15.3])


def test_documented_example_latitude_weights():
    fcst, obs = _example()
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    result = multiplicative_bias(fcst, obs, weights=weights)
    # per-latitude sums: fcst [4.4, 9.3, 13.8], obs [5.2, 9.2, 13.2]
    # with cos(lat) weights: 24.165353/24.190287 = 0.998969
    np.testing.assert_allclose(result.values, 0.99896924, rtol=1e-7)


# LOOKS WRONG: "Will return a np.inf where the mean of obs is 0" is stated without qualification; I would expect NaN when the mean of fcst is also 0 and -inf when it is negative, because that is how 0/0 and negative/0 are defined.

# NOT SETTLED: When a value is missing (NaN) in only one of fcst or obs, should that pair be dropped from both means, or should each mean skip only its own missing values?
