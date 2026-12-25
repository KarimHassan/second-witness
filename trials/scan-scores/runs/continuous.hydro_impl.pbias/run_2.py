import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import pbias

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


def _line(values):
    return xr.DataArray(values, dims=["x"], coords={"x": np.arange(len(values))})


def test_overforecast_is_positive():
    # 100 * ((3-2) + (5-4)) / (2+4) = 100 * 2/6 = 33.333...
    result = pbias(_line([3.0, 5.0]), _line([2.0, 4.0]))
    np.testing.assert_allclose(result.values, 100 * 2 / 6)


def test_underforecast_is_negative():
    # 100 * ((1-2) + (3-4)) / (2+4) = 100 * -2/6 = -33.333...
    result = pbias(_line([1.0, 3.0]), _line([2.0, 4.0]))
    np.testing.assert_allclose(result.values, -100 * 2 / 6)


def test_perfect_forecast_is_zero():
    result = pbias(_obs(), _obs())
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_ratio_of_sums_not_mean_of_ratios():
    # ratio of sums: 100 * ((2-1) + (10-10)) / 11 = 9.0909...
    # (mean of pointwise ratios would be 50)
    result = pbias(_line([2.0, 10.0]), _line([1.0, 10.0]))
    np.testing.assert_allclose(result.values, 100 / 11)


def test_errors_cancel():
    # 100 * ((3-2) + (3-4)) / 6 = 0
    result = pbias(_line([3.0, 3.0]), _line([2.0, 4.0]))
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_negative_observations_keep_signed_denominator():
    # 100 * ((-1 - -2) + (-3 - -4)) / (-2 + -4) = 100 * 2/-6 = -33.333...
    result = pbias(_line([-1.0, -3.0]), _line([-2.0, -4.0]))
    np.testing.assert_allclose(result.values, -100 * 2 / 6)


def test_scale_invariance():
    # scaling both by 1000 cancels in the ratio: -0.1/27.6 * 100
    result = pbias(_fcst() * 1000, _obs() * 1000)
    np.testing.assert_allclose(result.values, 100 * -0.1 / 27.6)


def test_reduce_all_by_default():
    # sum fcst = 13.3 + 14.2 = 27.5; sum obs = 12.3 + 15.3 = 27.6
    result = pbias(_fcst(), _obs())
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 100 * (27.5 - 27.6) / 27.6)


def test_preserve_time():
    # t1: 100 * (13.3-12.3)/12.3; t2: 100 * (14.2-15.3)/15.3
    result = pbias(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [100 * 1.0 / 12.3, 100 * -1.1 / 15.3])


def test_reduce_dims_matches_complementary_preserve():
    # same arithmetic as preserving time
    result = pbias(_fcst(), _obs(), reduce_dims=["lat", "lon"])
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [100 * 1.0 / 12.3, 100 * -1.1 / 15.3])


def test_preserve_lat():
    # lat -35: diff = 0.2 - 1.0 = -0.8, obs = 2.1 + 3.1 = 5.2
    # lat -30: diff = 0.3 - 0.2 = 0.1, obs = 4.1 + 5.1 = 9.2
    # lat -25: diff = 0.5 + 0.1 = 0.6, obs = 6.1 + 7.1 = 13.2
    result = pbias(_fcst(), _obs(), preserve_dims=["lat"])
    np.testing.assert_allclose(result.values, [-80 / 5.2, 10 / 9.2, 60 / 13.2])


def test_preserve_all_gives_pointwise_percent_bias():
    # each point: 100 * (f - o) / o
    fcst, obs = _fcst(), _obs()
    result = pbias(fcst, obs, preserve_dims="all")
    expected = 100 * (fcst.values - obs.values) / obs.values
    np.testing.assert_allclose(result.transpose("time", "lat", "lon").values, expected)


def test_weights_apply_to_numerator_and_denominator():
    # num = 1*(3-2) + 3*(3-4) = -2; den = 1*2 + 3*4 = 14
    result = pbias(_line([3.0, 3.0]), _line([2.0, 4.0]), weights=_line([1.0, 3.0]))
    np.testing.assert_allclose(result.values, 100 * -2 / 14)


def test_zero_weight_excludes_point():
    # only the first point counts: 100 * (3-2)/2 = 50
    result = pbias(_line([3.0, 100.0]), _line([2.0, 4.0]), weights=_line([1.0, 0.0]))
    np.testing.assert_allclose(result.values, 50.0)


def test_latitude_weights():
    # weights cos(lat); per-lat diff sums [-0.8, 0.1, 0.6], obs sums [5.2, 9.2, 13.2]
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    w35, w30, w25 = np.cos(np.deg2rad([35, 30, 25]))
    expected = 100 * (-0.8 * w35 + 0.1 * w30 + 0.6 * w25) / (5.2 * w35 + 9.2 * w30 + 13.2 * w25)
    result = pbias(_fcst(), _obs(), weights=weights)
    np.testing.assert_allclose(result.values, expected)
    # documented value
    np.testing.assert_allclose(result.values, -0.10307618, rtol=1e-6)


def test_zero_mean_obs_with_positive_bias_is_inf():
    # num = (1 - -1) + (2 - 1) = 3; den = -1 + 1 = 0; 3/0 = +inf
    result = pbias(_line([1.0, 2.0]), _line([-1.0, 1.0]))
    assert np.isposinf(result.values)


def test_dataset_inputs():
    # a: 100 * 2/6; b: 100 * -1/10
    fcst = xr.Dataset({"a": _line([3.0, 5.0]), "b": _line([4.0, 5.0])})
    obs = xr.Dataset({"a": _line([2.0, 4.0]), "b": _line([4.0, 6.0])})
    result = pbias(fcst, obs)
    np.testing.assert_allclose(result["a"].values, 100 * 2 / 6)
    np.testing.assert_allclose(result["b"].values, -10.0)


# LOOKS WRONG: Moriasi et al. (2007) is cited for this definition (100*sum(x - y)/sum(y), x = forecast), but I would expect 100*sum(obs - sim)/sum(obs) from that paper, where positive means underestimation, so the sign is opposite and the docs should say so.
# LOOKS WRONG: the text says pbias returns np.inf where mean obs is 0, but the equation gives -inf for a negative numerator and an undefined value (NaN) for 0/0, so the statement holds only for a positive numerator.

# NOT SETTLED: when fcst is NaN but obs is not (or the reverse), should that pair be dropped from both sums, or should each mean skip only its own NaNs?
