import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mae

TIMES = ["2024-01-01", "2024-01-02"]
LATS = [-35, -30, -25]
LONS = [140, 150]


def _example():
    coords = {"time": TIMES, "lat": LATS, "lon": LONS}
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


def _check(result, expected, dims=()):
    assert set(result.dims) == set(dims)
    if dims:
        result = result.transpose(*dims)
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-12)


def test_default_reduces_all_dimensions():
    fcst, obs = _example()
    # time 1: .3+.1+.3+.6+.6+.1 = 2.0; time 2: .5+.5+.3+.1+.2+.3 = 1.9
    # (2.0 + 1.9) / 12 = 0.325
    _check(mae(fcst, obs), 0.325)


def test_preserve_time():
    fcst, obs = _example()
    # [2.0 / 6, 1.9 / 6]
    _check(mae(fcst, obs, preserve_dims=["time"]), [2.0 / 6, 1.9 / 6], ("time",))


def test_reduce_time_and_lon():
    fcst, obs = _example()
    # lat -35: (.3+.1+.5+.5)/4 = .35
    # lat -30: (.3+.6+.3+.1)/4 = .325
    # lat -25: (.6+.1+.2+.3)/4 = .3
    result = mae(fcst, obs, reduce_dims=["time", "lon"])
    _check(result, [0.35, 0.325, 0.3], ("lat",))


def test_preserve_all_gives_pointwise_absolute_error():
    fcst = xr.DataArray([[1.0, -2.0], [3.0, 4.0]], dims=["x", "y"])
    obs = xr.DataArray([[4.0, 2.0], [3.0, -1.0]], dims=["x", "y"])
    # |1-4|=3, |-2-2|=4, |3-3|=0, |4-(-1)|=5
    result = mae(fcst, obs, preserve_dims="all")
    _check(result, [[3.0, 4.0], [0.0, 5.0]], ("x", "y"))


def test_errors_of_opposite_sign_do_not_cancel():
    fcst = xr.DataArray([2.0, -2.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0], dims=["x"])
    # (|2| + |-2|) / 2 = 2
    _check(mae(fcst, obs), 2.0)


def test_swapping_fcst_and_obs_gives_same_result():
    fcst, obs = _example()
    # |f - o| = |o - f|, so both equal 3.9 / 12 = 0.325
    _check(mae(obs, fcst), 0.325)


def test_obs_broadcast_against_fcst():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 6.0]], dims=["x", "y"])
    obs = xr.DataArray([2.0, 4.0], dims=["y"])
    # errors: [[1, 2], [1, 2]]; mean over x = [1, 2]
    _check(mae(fcst, obs, preserve_dims=["y"]), [1.0, 2.0], ("y",))


def test_latitude_weights_match_documented_example():
    fcst, obs = _example()
    w = np.cos(np.deg2rad(LATS))
    weights = xr.DataArray(w, coords={"lat": LATS}, dims=["lat"])
    # sum(w * [.35, .325, .3]) / sum(w), w = cos(lat)
    # = (.286703 + .281458 + .271892) / 2.591485 = 0.32415921
    result = mae(fcst, obs, weights=weights)
    np.testing.assert_allclose(result.values, 0.32415921, atol=1e-8)


def test_weights_are_normalised_by_their_sum():
    fcst = xr.DataArray([1.0, 5.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0], dims=["x"])
    weights = xr.DataArray([3.0, 1.0], dims=["x"])
    # (3*1 + 1*5) / (3 + 1) = 2
    _check(mae(fcst, obs, weights=weights), 2.0)


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([1.0, 100.0, 3.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0, 0.0], dims=["x"])
    weights = xr.DataArray([1.0, 0.0, 1.0], dims=["x"])
    # (1*1 + 0*100 + 1*3) / 2 = 2
    _check(mae(fcst, obs, weights=weights), 2.0)


def test_angular_uses_shortest_circular_difference():
    fcst = xr.DataArray([350.0, 10.0, 90.0, 0.0], dims=["x"])
    obs = xr.DataArray([10.0, 350.0, 45.0, 180.0], dims=["x"])
    # 360-340=20, 360-340=20, 45, 180
    result = mae(fcst, obs, is_angular=True, preserve_dims="all")
    _check(result, [20.0, 20.0, 45.0, 180.0], ("x",))


def test_angular_mean():
    fcst = xr.DataArray([359.0, 180.0], dims=["x"])
    obs = xr.DataArray([2.0, 90.0], dims=["x"])
    # (3 + 90) / 2 = 46.5
    _check(mae(fcst, obs, is_angular=True), 46.5)


def test_non_angular_does_not_wrap():
    fcst = xr.DataArray([350.0], dims=["x"])
    obs = xr.DataArray([10.0], dims=["x"])
    # |350 - 10| = 340
    _check(mae(fcst, obs), 340.0)


def test_dataset_inputs_are_scored_per_variable():
    fcst = xr.Dataset({"a": ("x", [1.0, 3.0]), "b": ("x", [10.0, 20.0])})
    obs = xr.Dataset({"a": ("x", [0.0, 0.0]), "b": ("x", [13.0, 15.0])})
    result = mae(fcst, obs)
    # a: (1 + 3) / 2 = 2; b: (3 + 5) / 2 = 4
    np.testing.assert_allclose(result["a"].values, 2.0)
    np.testing.assert_allclose(result["b"].values, 4.0)


def test_negative_weights_are_rejected():
    fcst = xr.DataArray([1.0, 2.0], dims=["x"])
    obs = xr.DataArray([0.0, 0.0], dims=["x"])
    weights = xr.DataArray([1.0, -1.0], dims=["x"])
    # documented: weights must not contain negative values
    with pytest.raises(ValueError):
        mae(fcst, obs, weights=weights)


# NOT SETTLED: NaN in fcst or obs may be skipped or may propagate to the score; which should mae do?
