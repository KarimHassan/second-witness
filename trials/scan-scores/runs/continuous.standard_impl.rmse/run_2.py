import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import rmse


def _da(values, dims=("x",)):
    values = np.asarray(values, dtype=float)
    coords = {dim: np.arange(size) for dim, size in zip(dims, values.shape)}
    return xr.DataArray(values, dims=list(dims), coords=coords)


def _grid():
    fcst = _da([[3, 4], [6, 8]], dims=("x", "y"))
    obs = _da([[0, 0], [0, 0]], dims=("x", "y"))
    return fcst, obs


def _example():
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


def test_basic_value():
    # errors 0, -2, 3, 0; squares sum 13; 13/4 = 3.25; sqrt(3.25)
    result = rmse(_da([1, 2, 3, 4]), _da([1, 4, 0, 4]))
    assert result.dims == ()
    np.testing.assert_allclose(result.values, np.sqrt(3.25))


def test_perfect_forecast_is_zero():
    data = _da([-2.5, 0, 7])
    # every error is 0, so sqrt(0/3) = 0
    np.testing.assert_allclose(rmse(data, data).values, 0.0)


def test_symmetric_in_fcst_and_obs():
    a = _da([1, 2])
    b = _da([4, 6])
    # sqrt((3^2 + 4^2)/2) = sqrt(12.5)
    np.testing.assert_allclose(rmse(a, b).values, np.sqrt(12.5))
    np.testing.assert_allclose(rmse(b, a).values, np.sqrt(12.5))


def test_all_dimensions_reduced_by_default():
    fcst, obs = _grid()
    # (9 + 16 + 36 + 64)/4 = 31.25
    np.testing.assert_allclose(rmse(fcst, obs).values, np.sqrt(31.25))


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "y"}, {"reduce_dims": ["y"]}, {"preserve_dims": ["x"]}])
def test_reduce_over_y(kwargs):
    fcst, obs = _grid()
    result = rmse(fcst, obs, **kwargs)
    assert result.dims == ("x",)
    # x=0: (9 + 16)/2 = 12.5; x=1: (36 + 64)/2 = 50
    np.testing.assert_allclose(result.values, np.sqrt([12.5, 50.0]))


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "x"}, {"preserve_dims": "y"}])
def test_reduce_over_x(kwargs):
    fcst, obs = _grid()
    result = rmse(fcst, obs, **kwargs)
    assert result.dims == ("y",)
    # y=0: (9 + 36)/2 = 22.5; y=1: (16 + 64)/2 = 40
    np.testing.assert_allclose(result.values, np.sqrt([22.5, 40.0]))


def test_preserve_all_gives_absolute_errors():
    fcst = _da([[1, -2], [3, 4]], dims=("x", "y"))
    obs = _da([[4, 2], [3, -1]], dims=("x", "y"))
    result = rmse(fcst, obs, preserve_dims="all")
    # |1-4| = 3, |-2-2| = 4, |3-3| = 0, |4-(-1)| = 5
    np.testing.assert_allclose(result.transpose("x", "y").values, [[3, 4], [0, 5]])


def test_broadcasts_obs_across_fcst_dimension():
    fcst = _da([[1, 2], [3, 4]], dims=("x", "y"))
    obs = _da([1, 1], dims=("y",))
    # errors 0, 1, 2, 3; (0 + 1 + 4 + 9)/4 = 3.5
    np.testing.assert_allclose(rmse(fcst, obs).values, np.sqrt(3.5))


def test_weighted_mean_of_squares():
    result = rmse(_da([1, 3]), _da([0, 0]), weights=_da([3, 1]))
    # (3*1 + 1*9)/(3 + 1) = 3
    np.testing.assert_allclose(result.values, np.sqrt(3.0))


def test_zero_weight_excludes_point():
    result = rmse(_da([2, 100]), _da([0, 0]), weights=_da([1, 0]))
    # (1*4 + 0*10000)/1 = 4; sqrt = 2
    np.testing.assert_allclose(result.values, 2.0)


def test_weights_broadcast_with_preserved_dimension():
    fcst, obs = _grid()
    result = rmse(fcst, obs, preserve_dims="x", weights=_da([1, 3], dims=("y",)))
    # x=0: (9 + 3*16)/4 = 14.25; x=1: (36 + 3*64)/4 = 57
    np.testing.assert_allclose(result.values, np.sqrt([14.25, 57.0]))


@pytest.mark.parametrize(
    "fcst, obs, expected",
    [
        (350, 10, 20),  # 360 - |350 - 10| = 20
        (10, 350, 20),  # same separation, reversed
        (359, 1, 2),  # 360 - 358 = 2
        (90, 45, 45),  # |90 - 45| = 45
        (0, 180, 180),  # opposite directions
        (0, 360, 0),  # same direction
    ],
)
def test_angular_single_difference(fcst, obs, expected):
    result = rmse(_da([fcst]), _da([obs]), is_angular=True)
    np.testing.assert_allclose(result.values, expected, atol=1e-10)


def test_angular_multiple_points():
    result = rmse(_da([350, 100]), _da([10, 70]), is_angular=True)
    # differences 20 and 30; (400 + 900)/2 = 650
    np.testing.assert_allclose(result.values, np.sqrt(650.0))


def test_not_angular_by_default():
    # |350 - 10| = 340
    np.testing.assert_allclose(rmse(_da([350]), _da([10])).values, 340.0)


def test_dataset_inputs():
    fcst = xr.Dataset({"a": _da([3, 4]), "b": _da([1, 1])})
    obs = xr.Dataset({"a": _da([0, 0]), "b": _da([0, 0])})
    result = rmse(fcst, obs)
    # a: (9 + 16)/2 = 12.5; b: (1 + 1)/2 = 1
    np.testing.assert_allclose(result["a"].values, np.sqrt(12.5))
    np.testing.assert_allclose(result["b"].values, 1.0)


def test_documented_example_unweighted():
    fcst, obs = _example()
    # day 1 squares sum 0.92, day 2 squares sum 0.73; (0.92 + 0.73)/12 = 0.1375
    np.testing.assert_allclose(rmse(fcst, obs).values, np.sqrt(0.1375))


def test_documented_example_preserve_time():
    fcst, obs = _example()
    result = rmse(fcst, obs, preserve_dims=["time"])
    # day 1: 0.92/6; day 2: 0.73/6
    np.testing.assert_allclose(result.values, np.sqrt([0.92 / 6, 0.73 / 6]))


def test_documented_example_latitude_weighted():
    fcst, obs = _example()
    lats = [-35, -30, -25]
    cos_lat = np.cos(np.deg2rad(lats))
    weights = xr.DataArray(cos_lat, coords={"lat": lats}, dims=["lat"])
    result = rmse(fcst, obs, weights=weights)
    # squared-error sums by latitude: 0.60, 0.55, 0.50 (4 points each)
    # sum(cos(lat) * sum_sq) / (4 * sum(cos(lat))), approximately 0.370243 after sqrt
    expected = np.sqrt(np.dot(cos_lat, [0.60, 0.55, 0.50]) / (4 * cos_lat.sum()))
    np.testing.assert_allclose(result.values, expected)
    np.testing.assert_allclose(result.values, 0.37024263, atol=1e-8)


# LOOKS WRONG: "Returns" says a single number with all dimensions reduced, then "Otherwise" without any condition; I would expect "if no dimensions are preserved, a single number; otherwise ...", because the condition for the first case is missing.

# NOT SETTLED: NaN in fcst or obs could be skipped or could propagate to the result; which should happen, with and without weights?
# NOT SETTLED: when fcst and obs coordinates only partly overlap and preserve_dims is not 'all', should the score use the intersection or reject the inputs?
