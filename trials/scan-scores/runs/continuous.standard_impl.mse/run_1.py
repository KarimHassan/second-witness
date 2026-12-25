import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mse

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
    return _grid([[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]])


def _fcst():
    return _grid([[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]])


def _line(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim], coords={dim: np.arange(len(values))})


def _check(result, expected):
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-12)


def test_simple_mean_of_squared_errors():
    result = mse(_line([1, 2, 3, 4]), _line([2, 2, 1, 7]))
    assert result.dims == ()
    # errors -1, 0, 2, -3; (1 + 0 + 4 + 9) / 4 = 3.5
    _check(result, 3.5)


def test_perfect_forecast_is_zero():
    data = _line([-2.5, 0.0, 8.0])
    # (0 + 0 + 0) / 3 = 0
    _check(mse(data, data.copy()), 0.0)


def test_swapping_fcst_and_obs_gives_same_value():
    # errors +/-3 and +/-4; (9 + 16) / 2 = 12.5
    a, b = _line([3, 0]), _line([0, 4])
    _check(mse(a, b), 12.5)
    _check(mse(b, a), 12.5)


def test_documented_example_all_dims():
    # time 1 squares: .09 + .01 + .09 + .36 + .36 + .01 = 0.92
    # time 2 squares: .25 + .25 + .09 + .01 + .04 + .09 = 0.73
    # (0.92 + 0.73) / 12 = 0.1375
    _check(mse(_fcst(), _obs()), 0.1375)


@pytest.mark.parametrize(
    "kwargs",
    [{"preserve_dims": ["time"]}, {"preserve_dims": "time"}, {"reduce_dims": ["lat", "lon"]}],
)
def test_keep_time_dimension(kwargs):
    result = mse(_fcst(), _obs(), **kwargs)
    assert result.dims == ("time",)
    # 0.92 / 6, 0.73 / 6
    _check(result, [0.92 / 6, 0.73 / 6])


def test_reduce_single_dim_given_as_string():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 5.0]], dims=["a", "b"])
    obs = xr.DataArray([[0.0, 0.0], [0.0, 0.0]], dims=["a", "b"])
    result = mse(fcst, obs, reduce_dims="b")
    assert result.dims == ("a",)
    # (1 + 4) / 2 = 2.5; (9 + 25) / 2 = 17
    _check(result, [2.5, 17.0])


def test_preserve_all_gives_pointwise_squared_errors():
    fcst = _line([1, 5, -2])
    obs = _line([4, 5, 2])
    result = mse(fcst, obs, preserve_dims="all")
    assert result.dims == ("x",)
    # (-3)^2 = 9, 0^2 = 0, (-4)^2 = 16
    _check(result, [9.0, 0.0, 16.0])


def test_documented_example_latitude_weights():
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    # per-latitude means: 0.60/4 = .15, 0.55/4 = .1375, 0.50/4 = .125
    # sum(cos(lat) * mean) / sum(cos(lat)) = 0.3552397730 / 2.5914852351 = 0.13707961
    result = mse(_fcst(), _obs(), weights=weights)
    np.testing.assert_allclose(result.values, 0.13707961, rtol=0, atol=1e-8)


def test_weighted_mean_is_normalised_by_sum_of_weights():
    # squared errors 1, 4, 9; (1*1 + 4*2 + 9*3) / (1 + 2 + 3) = 36 / 6 = 6
    result = mse(_line([1, 2, 3]), _line([0, 0, 0]), weights=_line([1, 2, 3]))
    _check(result, 6.0)


def test_zero_weight_excludes_point():
    # (1*1 + 0*10000 + 1*9) / 2 = 5
    result = mse(_line([1, 100, 3]), _line([0, 0, 0]), weights=_line([1, 0, 1]))
    _check(result, 5.0)


@pytest.mark.parametrize(
    "fcst, obs, expected",
    [
        (350.0, 10.0, 400.0),  # shortest separation 20; 20^2 = 400
        (10.0, 350.0, 400.0),  # shortest separation 20; 20^2 = 400
        (0.0, 270.0, 8100.0),  # shortest separation 90; 90^2 = 8100
        (90.0, 60.0, 900.0),  # shortest separation 30; 30^2 = 900
        (0.0, 360.0, 0.0),  # same direction; 0^2 = 0
    ],
)
def test_angular_pointwise(fcst, obs, expected):
    result = mse(_line([fcst]), _line([obs]), is_angular=True)
    _check(result, expected)


def test_angular_mean():
    result = mse(_line([355, 180]), _line([5, 150]), is_angular=True)
    # separations 10 and 30; (100 + 900) / 2 = 500
    _check(result, 500.0)


def test_non_angular_does_not_wrap():
    # (350 - 10)^2 = 115600
    _check(mse(_line([350]), _line([10])), 115600.0)


def test_obs_broadcast_over_extra_forecast_dim():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=["model", "x"])
    obs = xr.DataArray([1.0, 1.0], dims=["x"])
    result = mse(fcst, obs, preserve_dims="model")
    # (0 + 1) / 2 = 0.5; (4 + 9) / 2 = 6.5
    _check(result, [0.5, 6.5])


# LOOKS WRONG: "Returns" says the result is the "mean absolute error", I would expect "mean squared error", because the function name, summary and equation all square the differences.
# LOOKS WRONG: "Returns" says a single number with all dimensions reduced, followed by a dangling "Otherwise:", I would expect the single number to be conditional on neither reduce_dims nor preserve_dims being given, because both arguments allow dimensions to be kept.

# NOT SETTLED: NaN in fcst or obs, should those pairs be skipped (n counting only valid pairs) or should the NaN propagate to the result?
# NOT SETTLED: fcst and obs with only partly overlapping coordinate labels when dimensions are reduced, should the score use just the shared labels or should this be an error?
