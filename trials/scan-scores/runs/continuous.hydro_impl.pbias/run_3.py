import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import pbias


def _pair():
    coords = {"station": ["a", "b"], "time": [0, 1]}
    fcst = xr.DataArray([[2.0, 4.0], [6.0, 8.0]], dims=["station", "time"], coords=coords)
    obs = xr.DataArray([[1.0, 5.0], [4.0, 8.0]], dims=["station", "time"], coords=coords)
    return fcst, obs


def _docstring_data():
    coords = {
        "time": ["2024-01-01", "2024-01-02"],
        "lat": [-35, -30, -25],
        "lon": [140, 150],
    }
    obs = xr.DataArray(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ],
        coords=coords,
        dims=["time", "lat", "lon"],
    )
    fcst = xr.DataArray(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ],
        coords=coords,
        dims=["time", "lat", "lon"],
    )
    return fcst, obs


def test_all_dims_reduced_by_default():
    fcst, obs = _pair()
    result = pbias(fcst, obs)
    assert result.dims == ()
    # diffs: 1, -1, 2, 0 -> 2; obs: 1+5+4+8 = 18; 100*2/18
    np.testing.assert_allclose(result.values, 100 * 2 / 18)


def test_ratio_of_sums_not_mean_of_ratios():
    fcst = xr.DataArray([2.0, 100.0], dims=["x"])
    obs = xr.DataArray([1.0, 100.0], dims=["x"])
    # 100*(1+0)/(1+100) = 100/101; a mean of pointwise ratios would give 50
    np.testing.assert_allclose(pbias(fcst, obs).values, 100 / 101)


def test_overforecast_is_positive():
    fcst = xr.DataArray([3.0, 3.0], dims=["x"])
    obs = xr.DataArray([2.0, 2.0], dims=["x"])
    # 100*(1+1)/(2+2) = 50
    np.testing.assert_allclose(pbias(fcst, obs).values, 50.0)


def test_underforecast_is_negative():
    fcst = xr.DataArray([1.0, 1.0], dims=["x"])
    obs = xr.DataArray([2.0, 2.0], dims=["x"])
    # 100*(-1-1)/(2+2) = -50
    np.testing.assert_allclose(pbias(fcst, obs).values, -50.0)


def test_perfect_forecast_is_zero():
    _, obs = _pair()
    # numerator 0, denominator 18
    np.testing.assert_allclose(pbias(obs, obs).values, 0.0)


def test_negative_observations_keep_signed_denominator():
    fcst = xr.DataArray([-1.0, -2.0], dims=["x"])
    obs = xr.DataArray([-2.0, -4.0], dims=["x"])
    # 100*(1+2)/(-6) = -50
    np.testing.assert_allclose(pbias(fcst, obs).values, -50.0)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_reduce_over_time(kwargs):
    fcst, obs = _pair()
    result = pbias(fcst, obs, **kwargs)
    assert result.dims == ("station",)
    # a: 100*(1-1)/(1+5) = 0; b: 100*(2+0)/(4+8) = 100*2/12
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [0.0, 100 * 2 / 12])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "station"}, {"preserve_dims": "time"}])
def test_reduce_over_station(kwargs):
    fcst, obs = _pair()
    result = pbias(fcst, obs, **kwargs)
    assert result.dims == ("time",)
    # t0: 100*(1+2)/(1+4) = 60; t1: 100*(-1+0)/(5+8) = -100/13
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [60.0, -100 / 13])


def test_preserve_all_gives_pointwise_values():
    fcst, obs = _pair()
    result = pbias(fcst, obs, preserve_dims="all").transpose("station", "time")
    # 100*1/1, 100*(-1)/5, 100*2/4, 100*0/8
    np.testing.assert_allclose(result.values, [[100.0, -20.0], [50.0, 0.0]])


def test_weights_applied_to_numerator_and_denominator():
    fcst, obs = _pair()
    weights = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=["station", "time"], coords=obs.coords)
    # num: 1*1 + 2*(-1) + 3*2 + 4*0 = 5; den: 1*1 + 2*5 + 3*4 + 4*8 = 55
    np.testing.assert_allclose(pbias(fcst, obs, weights=weights).values, 100 * 5 / 55)


def test_weights_broadcast_with_preserved_dim():
    fcst, obs = _pair()
    weights = xr.DataArray([3.0, 1.0], dims=["time"], coords={"time": [0, 1]})
    result = pbias(fcst, obs, preserve_dims="station", weights=weights)
    # a: 100*(3*1 - 1)/(3*1 + 5) = 25; b: 100*(3*2 + 0)/(3*4 + 8) = 30
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [25.0, 30.0])


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([3.0, 100.0], dims=["x"])
    obs = xr.DataArray([2.0, 1.0], dims=["x"])
    weights = xr.DataArray([1.0, 0.0], dims=["x"])
    # 100*(1*1 + 0*99)/(1*2 + 0*1) = 50
    np.testing.assert_allclose(pbias(fcst, obs, weights=weights).values, 50.0)


def test_zero_observed_mean_with_positive_bias_is_inf():
    fcst = xr.DataArray([1.0, 2.0], dims=["x"])
    obs = xr.DataArray([-1.0, 1.0], dims=["x"])
    # 100*(2+1)/0 = +inf
    assert np.isposinf(pbias(fcst, obs).values)


def test_dataset_inputs():
    fcst, obs = _pair()
    result = pbias(xr.Dataset({"v": fcst}), xr.Dataset({"v": obs}))
    # 100*2/18
    np.testing.assert_allclose(result["v"].values, 100 * 2 / 18)


def test_docstring_example_all_dims():
    fcst, obs = _docstring_data()
    # fcst sum 27.5, obs sum 27.6; 100*(-0.1)/27.6
    np.testing.assert_allclose(pbias(fcst, obs).values, 100 * -0.1 / 27.6)


def test_docstring_example_preserve_time():
    fcst, obs = _docstring_data()
    result = pbias(fcst, obs, preserve_dims=["time"])
    # day 1: 100*(13.3-12.3)/12.3; day 2: 100*(14.2-15.3)/15.3
    np.testing.assert_allclose(result.values, [100 * 1.0 / 12.3, 100 * -1.1 / 15.3])


def test_docstring_example_latitude_weights():
    fcst, obs = _docstring_data()
    w = np.cos(np.deg2rad([-35, -30, -25]))
    weights = xr.DataArray(w, coords={"lat": [-35, -30, -25]}, dims=["lat"])
    # per-latitude sums of (fcst-obs): -0.8, 0.1, 0.6; of obs: 5.2, 9.2, 13.2
    expected = 100 * (-0.8 * w[0] + 0.1 * w[1] + 0.6 * w[2]) / (5.2 * w[0] + 9.2 * w[1] + 13.2 * w[2])
    np.testing.assert_allclose(pbias(fcst, obs, weights=weights).values, expected)


# LOOKS WRONG: the equation is 100*sum(fcst - obs)/sum(obs) while citing Moriasi et al. (2007), I would expect 100*sum(obs - fcst)/sum(obs) or a stated departure, because that paper defines positive PBIAS as underestimation, the opposite of this sign.
# LOOKS WRONG: "will return np.inf where the mean of obs is 0", I would expect +inf, -inf or NaN according to the numerator, because the equation gives -inf for a negative bias over zero and 0/0 is undefined.

# NOT SETTLED: a NaN in only one of fcst or obs at some point, should that pair be dropped from both sums, only from the sums containing the NaN, or make the result NaN?
