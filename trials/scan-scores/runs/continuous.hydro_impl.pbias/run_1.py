import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import pbias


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


def _da(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim])


def test_overforecast_is_positive():
    result = pbias(_da([2, 4, 6]), _da([1, 3, 4]))
    # 100 * (1 + 1 + 2) / (1 + 3 + 4) = 100 * 4 / 8 = 50
    np.testing.assert_allclose(result.values, 50.0)


def test_underforecast_is_negative():
    result = pbias(_da([1, 2]), _da([2, 6]))
    # 100 * (-1 - 4) / (2 + 6) = 100 * -5 / 8 = -62.5
    np.testing.assert_allclose(result.values, -62.5)


def test_perfect_forecast_is_zero():
    result = pbias(_da([1, 5, 9]), _da([1, 5, 9]))
    # 100 * 0 / 15 = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_ratio_of_sums_not_mean_of_ratios():
    result = pbias(_da([2, 10]), _da([1, 10]))
    # 100 * (1 + 0) / 11 = 9.0909...; the mean of pointwise percentages would be 50
    np.testing.assert_allclose(result.values, 100 / 11)


def test_negative_observation_mean_keeps_sign_of_denominator():
    result = pbias(_da([-1, -2]), _da([-2, -4]))
    # 100 * (1 + 2) / (-2 - 4) = 100 * 3 / -6 = -50
    np.testing.assert_allclose(result.values, -50.0)


def test_scale_invariance():
    result = pbias(_da([2000, 4000, 6000]), _da([1000, 3000, 4000]))
    # 100 * 4000 / 8000 = 50
    np.testing.assert_allclose(result.values, 50.0)


def test_zero_observation_mean_with_positive_bias_is_inf():
    result = pbias(_da([2, 2]), _da([-1, 1]))
    # 100 * (3 + 1) / (-1 + 1) = 400 / 0 = +inf
    assert np.isposinf(result.values)


def test_documented_example_all_dims():
    fcst, obs = _example_data()
    # sum(fcst) = 27.5, sum(obs) = 27.6; 100 * -0.1 / 27.6 = -0.36231884
    np.testing.assert_allclose(pbias(fcst, obs).values, 100 * -0.1 / 27.6)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["time"]}, {"reduce_dims": ["lat", "lon"]}])
def test_documented_example_by_time(kwargs):
    fcst, obs = _example_data()
    result = pbias(fcst, obs, **kwargs)
    assert result.dims == ("time",)
    # time 1: 100 * (13.3 - 12.3) / 12.3 = 8.1300813
    # time 2: 100 * (14.2 - 15.3) / 15.3 = -7.18954248
    np.testing.assert_allclose(result.values, [100 * 1.0 / 12.3, 100 * -1.1 / 15.3])


def test_latitude_weights():
    fcst, obs = _example_data()
    w = np.cos(np.deg2rad([-35, -30, -25]))
    weights = xr.DataArray(w, coords={"lat": [-35, -30, -25]}, dims=["lat"])
    result = pbias(fcst, obs, weights=weights)
    # per-lat sum(fcst - obs) over time and lon: -0.8, 0.1, 0.6
    # per-lat sum(obs): 5.2, 9.2, 13.2
    # 100 * sum(w * diff) / sum(w * obs) = -0.10307618
    expected = 100 * (-0.8 * w[0] + 0.1 * w[1] + 0.6 * w[2]) / (5.2 * w[0] + 9.2 * w[1] + 13.2 * w[2])
    np.testing.assert_allclose(result.values, expected)


def test_integer_weights_apply_to_numerator_and_denominator():
    result = pbias(_da([2, 8]), _da([1, 10]), weights=_da([3, 1]))
    # 100 * (3*1 + 1*-2) / (3*1 + 1*10) = 100 * 1 / 13
    np.testing.assert_allclose(result.values, 100 / 13)


def test_preserve_all_gives_pointwise_percent_error():
    result = pbias(_da([2, 3, 5]), _da([1, 4, 5]), preserve_dims="all")
    # 100*1/1 = 100; 100*-1/4 = -25; 100*0/5 = 0
    np.testing.assert_allclose(result.values, [100.0, -25.0, 0.0])


def test_dataset_input():
    fcst = xr.Dataset({"a": _da([2, 4]), "b": _da([1, 2])})
    obs = xr.Dataset({"a": _da([1, 3]), "b": _da([2, 6])})
    result = pbias(fcst, obs)
    # a: 100 * 2 / 4 = 50; b: 100 * -5 / 8 = -62.5
    np.testing.assert_allclose(result["a"].values, 50.0)
    np.testing.assert_allclose(result["b"].values, -62.5)


# LOOKS WRONG: the equation 100*sum(fcst - obs)/sum(obs) is given with Moriasi et al. (2007) as a reference, but I would expect that source's PBIAS to be 100*sum(obs - sim)/sum(obs), where positive means underestimation, so the sign is reversed and the docs should say so.
# LOOKS WRONG: the documentation says np.inf is returned where the mean of obs is 0, but by the equation a negative bias over zero gives -inf and a zero bias over zero gives NaN.

# NOT SETTLED: a NaN in only one of fcst or obs at some point could drop that pair from both sums or only from the sum where it appears; should the numerator and denominator use only jointly valid pairs?
