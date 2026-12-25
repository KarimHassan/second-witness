import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import rmse


def _example_data():
    coords = {
        "time": ["2024-01-01", "2024-01-02"],
        "lat": [-35, -30, -25],
        "lon": [140, 150],
    }
    dims = ["time", "lat", "lon"]
    obs = xr.DataArray(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ],
        coords=coords,
        dims=dims,
    )
    fcst = xr.DataArray(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ],
        coords=coords,
        dims=dims,
    )
    return fcst, obs


def _grid():
    coords = {"x": [0, 1], "y": [10, 20, 30]}
    fcst = xr.DataArray([[2.0, 4.0, 6.0], [1.0, 1.0, 1.0]], coords=coords, dims=["x", "y"])
    obs = xr.DataArray([[1.0, 2.0, 3.0], [5.0, 1.0, -1.0]], coords=coords, dims=["x", "y"])
    # errors: x=0 -> [1, 2, 3]; x=1 -> [-4, 0, 2]
    return fcst, obs


def test_all_dims_reduced_by_default():
    fcst, obs = _grid()
    result = rmse(fcst, obs)
    assert result.dims == ()
    # sqrt((1 + 4 + 9 + 16 + 0 + 4) / 6) = sqrt(34 / 6)
    np.testing.assert_allclose(result.values, np.sqrt(34 / 6))


def test_perfect_forecast_is_zero():
    fcst, _ = _grid()
    # every error is 0, so sqrt(0) = 0
    np.testing.assert_allclose(rmse(fcst, fcst).values, 0.0)


def test_symmetric_in_fcst_and_obs():
    fcst, obs = _grid()
    # (f - o)^2 == (o - f)^2, so both equal sqrt(34 / 6)
    np.testing.assert_allclose(rmse(obs, fcst).values, np.sqrt(34 / 6))


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "y"}, {"reduce_dims": ["y"]}, {"preserve_dims": ["x"]}])
def test_reduce_over_y(kwargs):
    fcst, obs = _grid()
    result = rmse(fcst, obs, **kwargs)
    assert result.dims == ("x",)
    # x=0: sqrt((1 + 4 + 9) / 3); x=1: sqrt((16 + 0 + 4) / 3)
    np.testing.assert_allclose(result.values, [np.sqrt(14 / 3), np.sqrt(20 / 3)])


def test_reduce_over_x():
    fcst, obs = _grid()
    result = rmse(fcst, obs, reduce_dims=["x"])
    assert result.dims == ("y",)
    # sqrt((1 + 16) / 2), sqrt((4 + 0) / 2), sqrt((9 + 4) / 2)
    np.testing.assert_allclose(result.values, [np.sqrt(8.5), np.sqrt(2.0), np.sqrt(6.5)])


def test_preserve_all_gives_absolute_error():
    fcst, obs = _grid()
    result = rmse(fcst, obs, preserve_dims="all").transpose("x", "y")
    # sqrt(error^2) = |error|
    np.testing.assert_allclose(result.values, [[1.0, 2.0, 3.0], [4.0, 0.0, 2.0]])


def test_obs_broadcast_against_fcst():
    fcst, _ = _grid()
    obs = xr.DataArray([1.0, 2.0, 3.0], coords={"y": [10, 20, 30]}, dims=["y"])
    result = rmse(fcst, obs, preserve_dims=["x"])
    # x=0: errors [1, 2, 3] -> sqrt(14 / 3)
    # x=1: errors [0, -1, -2] -> sqrt(5 / 3)
    np.testing.assert_allclose(result.values, [np.sqrt(14 / 3), np.sqrt(5 / 3)])


def test_documented_example_all_dims():
    fcst, obs = _example_data()
    # squared errors: time 1 sums to 0.92, time 2 to 0.73
    # sqrt((0.92 + 0.73) / 12) = sqrt(0.1375)
    np.testing.assert_allclose(rmse(fcst, obs).values, np.sqrt(0.1375))


def test_documented_example_preserve_time():
    fcst, obs = _example_data()
    result = rmse(fcst, obs, preserve_dims=["time"])
    assert result.dims == ("time",)
    # sqrt(0.92 / 6), sqrt(0.73 / 6)
    np.testing.assert_allclose(result.values, [np.sqrt(0.92 / 6), np.sqrt(0.73 / 6)])


def test_documented_example_latitude_weights():
    fcst, obs = _example_data()
    lats = [-35, -30, -25]
    w = np.cos(np.deg2rad(lats))
    weights = xr.DataArray(w, coords={"lat": lats}, dims=["lat"])
    # squared-error sums per latitude (over time and lon): 0.60, 0.55, 0.50
    # each latitude has 4 points
    # sqrt((0.60*w0 + 0.55*w1 + 0.50*w2) / (4 * (w0 + w1 + w2))) = 0.370243
    expected = np.sqrt((0.60 * w[0] + 0.55 * w[1] + 0.50 * w[2]) / (4 * w.sum()))
    np.testing.assert_allclose(rmse(fcst, obs, weights=weights).values, expected)
    np.testing.assert_allclose(rmse(fcst, obs, weights=weights).values, 0.37024263, rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_weights_are_normalised(scale):
    fcst = xr.DataArray([1.0, 3.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0], dims=["x"])
    weights = xr.DataArray([3.0 * scale, 1.0 * scale], dims=["x"])
    # sqrt((3*1 + 1*9) / (3 + 1)) = sqrt(3); a common scale cancels
    np.testing.assert_allclose(rmse(fcst, obs, weights=weights).values, np.sqrt(3.0))


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([1.0, 3.0, 100.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0, 0.0], dims=["x"])
    weights = xr.DataArray([1.0, 1.0, 0.0], dims=["x"])
    # sqrt((1 + 9 + 0) / 2) = sqrt(5)
    np.testing.assert_allclose(rmse(fcst, obs, weights=weights).values, np.sqrt(5.0))


def test_angular_wraps_around_north():
    fcst = xr.DataArray([350.0, 0.0], dims=["x"])
    obs = xr.DataArray([10.0, 270.0], dims=["x"])
    # circular differences are 20 and 90 degrees
    # sqrt((400 + 8100) / 2) = sqrt(4250)
    np.testing.assert_allclose(rmse(fcst, obs, is_angular=True).values, np.sqrt(4250.0))


def test_angular_preserve_all_gives_smallest_angle():
    fcst = xr.DataArray([359.0, 1.0, 90.0], dims=["x"])
    obs = xr.DataArray([1.0, 359.0, 300.0], dims=["x"])
    result = rmse(fcst, obs, preserve_dims="all", is_angular=True)
    # 360 - 358 = 2; 360 - 358 = 2; 360 - 210 = 150
    np.testing.assert_allclose(result.values, [2.0, 2.0, 150.0])


def test_not_angular_by_default():
    fcst = xr.DataArray([350.0], dims=["x"])
    obs = xr.DataArray([10.0], dims=["x"])
    # plain difference: sqrt(340^2) = 340
    np.testing.assert_allclose(rmse(fcst, obs).values, 340.0)


# LOOKS WRONG: the Returns section says "a single floating point number ... All dimensions will be reduced. Otherwise: ...", I would expect a stated condition such as "if reduce_dims and preserve_dims are both None", because without it "Otherwise" has nothing to contrast with.
# NOT SETTLED: NaN values in fcst or obs, should they be skipped (so n counts only valid pairs) or should they make the result NaN?
