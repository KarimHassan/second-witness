import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mean_error

TIMES = ["2024-01-01", "2024-01-02"]
LATS = [-35, -30, -25]
LONS = [140, 150]


def _make(values):
    return xr.DataArray(
        values,
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
        dims=["time", "lat", "lon"],
    )


def _obs():
    return _make(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ]
    )


def _fcst():
    return _make(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ]
    )


# fcst - obs:
# time 0: [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]]
# time 1: [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]]
ERRORS = [
    [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
    [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
]


def test_mean_over_all_dimensions():
    result = mean_error(_fcst(), _obs())
    assert result.dims == ()
    # time sums are 1.0 and -1.1, so (1.0 - 1.1) / 12 = -0.1 / 12
    np.testing.assert_allclose(result.values, -0.1 / 12)


def test_sign_is_forecast_minus_observation():
    fcst = xr.DataArray([5.0, 7.0], dims=["x"])
    obs = xr.DataArray([1.0, 2.0], dims=["x"])
    # ((5 - 1) + (7 - 2)) / 2 = 4.5
    np.testing.assert_allclose(mean_error(fcst, obs).values, 4.5)
    # ((1 - 5) + (2 - 7)) / 2 = -4.5
    np.testing.assert_allclose(mean_error(obs, fcst).values, -4.5)


def test_opposite_errors_cancel():
    fcst = xr.DataArray([3.0, 1.0], dims=["x"])
    obs = xr.DataArray([1.0, 3.0], dims=["x"])
    # (2 + (-2)) / 2 = 0
    np.testing.assert_allclose(mean_error(fcst, obs).values, 0.0, atol=1e-12)


def test_preserve_time():
    result = mean_error(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    assert list(result["time"].values) == TIMES
    # 1.0 / 6 and -1.1 / 6
    np.testing.assert_allclose(result.values, [1.0 / 6, -1.1 / 6])


@pytest.mark.parametrize("reduce_dims", ["time", ["time"]])
def test_reduce_time(reduce_dims):
    result = mean_error(_fcst(), _obs(), reduce_dims=reduce_dims)
    result = result.transpose("lat", "lon")
    # lat -35: (0.3 - 0.5) / 2, (-0.1 - 0.5) / 2
    # lat -30: (-0.3 - 0.3) / 2, (0.6 + 0.1) / 2
    # lat -25: (0.6 - 0.2) / 2, (-0.1 + 0.3) / 2
    expected = [[-0.1, -0.3], [-0.3, 0.35], [0.2, 0.1]]
    np.testing.assert_allclose(result.values, expected)


def test_reduce_lat_and_lon():
    result = mean_error(_fcst(), _obs(), reduce_dims=["lat", "lon"])
    assert result.dims == ("time",)
    # 1.0 / 6 and -1.1 / 6
    np.testing.assert_allclose(result.values, [1.0 / 6, -1.1 / 6])


def test_preserve_all_returns_pointwise_errors():
    result = mean_error(_fcst(), _obs(), preserve_dims="all")
    result = result.transpose("time", "lat", "lon")
    assert result.shape == (2, 3, 2)
    # each value is fcst - obs, listed in ERRORS
    np.testing.assert_allclose(result.values, ERRORS)


def test_latitude_weights():
    cos_lat = np.cos(np.deg2rad(LATS))
    weights = xr.DataArray(cos_lat, coords={"lat": LATS}, dims=["lat"])
    result = mean_error(_fcst(), _obs(), weights=weights)
    # error sums by lat over time and lon: -0.8, 0.1, 0.6 (4 points each)
    # sum(w * e) / sum(w)
    # = (-0.8*cos35 + 0.1*cos30 + 0.6*cos25) / (4 * (cos35 + cos30 + cos25))
    expected = np.dot([-0.8, 0.1, 0.6], cos_lat) / (4 * cos_lat.sum())
    np.testing.assert_allclose(result.values, expected)
    # value printed in the documentation example
    np.testing.assert_allclose(result.values, -0.00240542, atol=5e-9)


def test_weights_are_normalised_by_their_sum():
    fcst = xr.DataArray([2.0, 6.0], dims=["x"])
    obs = xr.DataArray([1.0, 2.0], dims=["x"])
    weights = xr.DataArray([3.0, 1.0], dims=["x"])
    # (3*1 + 1*4) / (3 + 1) = 1.75
    np.testing.assert_allclose(mean_error(fcst, obs, weights=weights).values, 1.75)


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([2.0, 100.0, 5.0], dims=["x"])
    obs = xr.DataArray([1.0, 0.0, 2.0], dims=["x"])
    weights = xr.DataArray([1.0, 0.0, 1.0], dims=["x"])
    # (1*1 + 0*100 + 1*3) / 2 = 2
    np.testing.assert_allclose(mean_error(fcst, obs, weights=weights).values, 2.0)


def test_weights_with_preserved_dimension():
    fcst = xr.DataArray([[2.0, 6.0], [4.0, 8.0]], dims=["t", "x"])
    obs = xr.DataArray([[1.0, 2.0], [1.0, 1.0]], dims=["t", "x"])
    weights = xr.DataArray([3.0, 1.0], dims=["x"])
    result = mean_error(fcst, obs, preserve_dims="t", weights=weights)
    # t0: (3*1 + 1*4) / 4 = 1.75; t1: (3*3 + 1*7) / 4 = 4.0
    np.testing.assert_allclose(result.values, [1.75, 4.0])


def test_dataset_inputs():
    fcst = xr.Dataset({"a": ("x", [2.0, 4.0]), "b": ("x", [1.0, 1.0])})
    obs = xr.Dataset({"a": ("x", [1.0, 1.0]), "b": ("x", [4.0, 2.0])})
    result = mean_error(fcst, obs)
    # a: (1 + 3) / 2 = 2
    np.testing.assert_allclose(result["a"].values, 2.0)
    # b: (-3 + -1) / 2 = -2
    np.testing.assert_allclose(result["b"].values, -2.0)


def test_inputs_are_not_modified():
    fcst, obs = _fcst(), _obs()
    mean_error(fcst, obs)
    xr.testing.assert_identical(fcst, _fcst())
    xr.testing.assert_identical(obs, _obs())


# NOT SETTLED: NaN in fcst or obs without weights, should that pair be skipped (mean over the valid points) or should the result be NaN?
