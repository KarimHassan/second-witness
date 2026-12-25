import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import rmse


def _da(values, dims, coords=None):
    return xr.DataArray(np.array(values, dtype=float), dims=dims, coords=coords)


def _check(result, expected, dims=()):
    assert set(result.dims) == set(dims)
    if dims:
        result = result.transpose(*dims)
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-10)


def _grid():
    coords = {"time": [0, 1], "x": [10, 20, 30]}
    fcst = _da([[2, 4, 6], [8, 10, 12]], ["time", "x"], coords)
    obs = _da([[1, 2, 3], [4, 5, 6]], ["time", "x"], coords)
    # errors: [[1, 2, 3], [4, 5, 6]]
    return fcst, obs


def _doc_data():
    coords = {
        "time": ["2024-01-01", "2024-01-02"],
        "lat": [-35, -30, -25],
        "lon": [140, 150],
    }
    dims = ["time", "lat", "lon"]
    obs = _da(
        [[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]],
        dims,
        coords,
    )
    fcst = _da(
        [[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]],
        dims,
        coords,
    )
    return fcst, obs


def test_all_dimensions_reduced_by_default():
    fcst, obs = _grid()
    # sqrt((1 + 4 + 9 + 16 + 25 + 36) / 6) = sqrt(91 / 6)
    _check(rmse(fcst, obs), np.sqrt(91 / 6))


def test_identical_inputs_give_zero():
    fcst, _ = _grid()
    # every error is 0, so sqrt(0 / 6) = 0
    _check(rmse(fcst, fcst.copy()), 0.0)


def test_sign_of_error_does_not_matter():
    fcst = _da([-3, 4], ["x"])
    obs = _da([0, 0], ["x"])
    # sqrt((9 + 16) / 2) = sqrt(12.5)
    _check(rmse(fcst, obs), np.sqrt(12.5))


def test_swapping_fcst_and_obs_gives_same_result():
    fcst, obs = _grid()
    # (f - o)^2 == (o - f)^2, so sqrt(91 / 6)
    _check(rmse(obs, fcst), np.sqrt(91 / 6))


def test_reduce_dims_x():
    fcst, obs = _grid()
    # time 0: sqrt((1 + 4 + 9) / 3); time 1: sqrt((16 + 25 + 36) / 3)
    expected = [np.sqrt(14 / 3), np.sqrt(77 / 3)]
    _check(rmse(fcst, obs, reduce_dims="x"), expected, ("time",))


def test_preserve_dims_x():
    fcst, obs = _grid()
    # sqrt((1 + 16) / 2), sqrt((4 + 25) / 2), sqrt((9 + 36) / 2)
    expected = [np.sqrt(8.5), np.sqrt(14.5), np.sqrt(22.5)]
    _check(rmse(fcst, obs, preserve_dims=["x"]), expected, ("x",))


def test_preserve_all_gives_absolute_errors():
    fcst = _da([[1, 5], [2, 0]], ["a", "b"])
    obs = _da([[4, 3], [2, 7]], ["a", "b"])
    # |1-4| = 3, |5-3| = 2, |2-2| = 0, |0-7| = 7
    _check(rmse(fcst, obs, preserve_dims="all"), [[3, 2], [0, 7]], ("a", "b"))


def test_obs_broadcasts_over_extra_forecast_dimension():
    fcst = _da([[1, 3], [5, 7]], ["model", "x"])
    obs = _da([1, 1], ["x"])
    # model 0: sqrt((0 + 4) / 2); model 1: sqrt((16 + 36) / 2)
    expected = [np.sqrt(2), np.sqrt(26)]
    _check(rmse(fcst, obs, preserve_dims="model"), expected, ("model",))


def test_weights_are_normalised_by_their_sum():
    fcst = _da([1, 3], ["x"])
    obs = _da([0, 0], ["x"])
    weights = _da([3, 1], ["x"])
    # sqrt((3*1 + 1*9) / (3 + 1)) = sqrt(3)
    _check(rmse(fcst, obs, weights=weights), np.sqrt(3))


def test_zero_weight_excludes_point():
    fcst = _da([2, 100, 4], ["x"])
    obs = _da([0, 0, 0], ["x"])
    weights = _da([1, 0, 1], ["x"])
    # sqrt((4 + 16) / 2) = sqrt(10)
    _check(rmse(fcst, obs, weights=weights), np.sqrt(10))


def test_weights_broadcast_with_preserved_dimension():
    fcst, obs = _grid()
    weights = _da([1, 0, 3], ["x"], {"x": [10, 20, 30]})
    # time 0: sqrt((1*1 + 0 + 3*9) / 4) = sqrt(7)
    # time 1: sqrt((1*16 + 0 + 3*36) / 4) = sqrt(31)
    expected = [np.sqrt(7), np.sqrt(31)]
    result = rmse(fcst, obs, preserve_dims="time", weights=weights)
    _check(result, expected, ("time",))


def test_documented_example_unweighted():
    fcst, obs = _doc_data()
    # squared errors sum: time 0 = 0.92, time 1 = 0.73; sqrt(1.65 / 12)
    _check(rmse(fcst, obs), np.sqrt(1.65 / 12))


def test_documented_example_preserve_time():
    fcst, obs = _doc_data()
    # sqrt(0.92 / 6) = 0.391578..., sqrt(0.73 / 6) = 0.348807...
    expected = [np.sqrt(0.92 / 6), np.sqrt(0.73 / 6)]
    _check(rmse(fcst, obs, preserve_dims=["time"]), expected, ("time",))


def test_documented_example_latitude_weighted():
    fcst, obs = _doc_data()
    cosines = np.cos(np.deg2rad([35, 30, 25]))
    weights = _da(cosines, ["lat"], {"lat": [-35, -30, -25]})
    # squared errors summed per lat over time and lon: 0.60, 0.55, 0.50
    # each lat holds 4 points; sqrt(sum(cos * S) / (4 * sum(cos))) = 0.370242...
    expected = np.sqrt(np.sum(cosines * [0.60, 0.55, 0.50]) / (4 * np.sum(cosines)))
    _check(rmse(fcst, obs, weights=weights), expected)


@pytest.mark.parametrize(
    "f, o, error",
    [
        (350, 10, 20),  # 360 - 340 = 20
        (10, 350, 20),  # 360 - 340 = 20
        (0, 180, 180),  # opposite directions
        (90, 45, 45),  # no wrap needed
        (0, 270, 90),  # 360 - 270 = 90
        (360, 0, 0),  # same direction
    ],
)
def test_angular_single_values(f, o, error):
    result = rmse(_da([f], ["x"]), _da([o], ["x"]), is_angular=True)
    _check(result, error)


def test_angular_aggregate():
    fcst = _da([355, 30], ["x"])
    obs = _da([5, 0], ["x"])
    # circular errors 10 and 30: sqrt((100 + 900) / 2) = sqrt(500)
    _check(rmse(fcst, obs, is_angular=True), np.sqrt(500))


def test_non_angular_does_not_wrap():
    fcst = _da([350], ["x"])
    obs = _da([10], ["x"])
    # |350 - 10| = 340
    _check(rmse(fcst, obs), 340.0)


# NOT SETTLED: NaN in fcst or obs is not addressed, so should missing pairs be skipped in the mean or should they make the result NaN?
# NOT SETTLED: For fcst and obs with only partly overlapping coordinate labels outside preserve_dims="all", should the score use the intersection or reject the inputs?
