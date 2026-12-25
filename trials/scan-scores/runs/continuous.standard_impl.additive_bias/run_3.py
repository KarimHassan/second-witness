import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import additive_bias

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
#   time 0: [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]]
#   time 1: [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]]


def _check(result, expected, dims):
    assert set(result.dims) == set(dims)
    np.testing.assert_allclose(result.transpose(*dims).values, expected, rtol=1e-7, atol=1e-12)


def test_default_reduces_all_dimensions():
    # time 0 sum = 1.0, time 1 sum = -1.1, so (1.0 - 1.1) / 12 = -0.1 / 12
    _check(additive_bias(_fcst(), _obs()), -0.1 / 12, [])


def test_preserve_time():
    # time 0: 1.0 / 6; time 1: -1.1 / 6
    result = additive_bias(_fcst(), _obs(), preserve_dims=["time"])
    _check(result, [1.0 / 6, -1.1 / 6], ["time"])
    assert list(result["time"].values) == TIMES


def test_preserve_lat():
    # lat -35: (0.3 - 0.1 - 0.5 - 0.5) / 4 = -0.2
    # lat -30: (-0.3 + 0.6 - 0.3 + 0.1) / 4 = 0.025
    # lat -25: (0.6 - 0.1 - 0.2 + 0.3) / 4 = 0.15
    result = additive_bias(_fcst(), _obs(), preserve_dims="lat")
    _check(result, [-0.2, 0.025, 0.15], ["lat"])


def test_reduce_lon():
    # mean of each pair along lon
    # time 0: (0.3-0.1)/2=0.1, (-0.3+0.6)/2=0.15, (0.6-0.1)/2=0.25
    # time 1: (-0.5-0.5)/2=-0.5, (-0.3+0.1)/2=-0.1, (-0.2+0.3)/2=0.05
    result = additive_bias(_fcst(), _obs(), reduce_dims="lon")
    _check(result, [[0.1, 0.15, 0.25], [-0.5, -0.1, 0.05]], ["time", "lat"])


def test_reduce_time_and_lat():
    # lon 140: (0.3 - 0.3 + 0.6 - 0.5 - 0.3 - 0.2) / 6 = -0.4 / 6
    # lon 150: (-0.1 + 0.6 - 0.1 - 0.5 + 0.1 + 0.3) / 6 = 0.3 / 6
    result = additive_bias(_fcst(), _obs(), reduce_dims=["time", "lat"])
    _check(result, [-0.4 / 6, 0.3 / 6], ["lon"])


def test_preserve_all_gives_pointwise_signed_error():
    # each element is forecast minus observation (table above)
    expected = [
        [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
        [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
    ]
    result = additive_bias(_fcst(), _obs(), preserve_dims="all")
    _check(result, expected, ["time", "lat", "lon"])


@pytest.mark.parametrize(
    "fcst_values, obs_values, expected",
    [
        ([3.0, 5.0], [1.0, 2.0], 2.5),  # (2 + 3) / 2 = 2.5, over-forecast is positive
        ([1.0, 2.0], [3.0, 5.0], -2.5),  # (-2 - 3) / 2 = -2.5, under-forecast is negative
        ([1.0, 5.0], [3.0, 3.0], 0.0),  # (-2 + 2) / 2 = 0, errors cancel
        ([-4.0, -1.0], [-1.0, -8.0], 2.0),  # (-3 + 7) / 2 = 2
    ],
)
def test_sign_convention(fcst_values, obs_values, expected):
    fcst = xr.DataArray(fcst_values, dims=["x"])
    obs = xr.DataArray(obs_values, dims=["x"])
    _check(additive_bias(fcst, obs), expected, [])


def test_broadcasts_obs_over_extra_forecast_dimension():
    fcst = xr.DataArray([[1.0, 4.0], [5.0, 8.0]], dims=["member", "x"])
    obs = xr.DataArray([2.0, 3.0], dims=["x"])
    # member 0: (-1 + 1) / 2 = 0; member 1: (3 + 5) / 2 = 4
    result = additive_bias(fcst, obs, preserve_dims="member")
    _check(result, [0.0, 4.0], ["member"])


def test_latitude_weights():
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    # per-lat error sums: -0.8, 0.1, 0.6, each over 4 points
    # sum(w * s) / (4 * sum(w))
    c35, c30, c25 = np.cos(np.deg2rad([35, 30, 25]))
    expected = (-0.8 * c35 + 0.1 * c30 + 0.6 * c25) / (4 * (c35 + c30 + c25))
    _check(additive_bias(_fcst(), _obs(), weights=weights), expected, [])


def test_non_uniform_weights_are_normalised():
    fcst = xr.DataArray([2.0, 4.0, 9.0], dims=["x"])
    obs = xr.DataArray([1.0, 1.0, 1.0], dims=["x"])
    weights = xr.DataArray([1.0, 2.0, 0.0], dims=["x"])
    # (1*1 + 2*3 + 0*8) / (1 + 2 + 0) = 7 / 3
    _check(additive_bias(fcst, obs, weights=weights), 7.0 / 3, [])


def test_weights_with_preserved_dimension():
    weights = xr.DataArray([3.0, 1.0], coords={"lon": LONS}, dims=["lon"])
    # time 0: lon sums 0.6 and 0.4; (3*0.6 + 0.4) / (3 * 4) = 2.2 / 12
    # time 1: lon sums -1.0 and -0.1; (3*-1.0 - 0.1) / 12 = -3.1 / 12
    result = additive_bias(_fcst(), _obs(), preserve_dims="time", weights=weights)
    _check(result, [2.2 / 12, -3.1 / 12], ["time"])


def test_dataset_inputs():
    fcst = xr.Dataset({"a": ("x", [2.0, 4.0]), "b": ("x", [0.0, 1.0])})
    obs = xr.Dataset({"a": ("x", [1.0, 1.0]), "b": ("x", [3.0, 2.0])})
    result = additive_bias(fcst, obs)
    # a: (1 + 3) / 2 = 2; b: (-3 - 1) / 2 = -2
    np.testing.assert_allclose(result["a"].values, 2.0)
    np.testing.assert_allclose(result["b"].values, -2.0)


def test_inputs_are_not_modified():
    fcst, obs = _fcst(), _obs()
    additive_bias(fcst, obs)
    xr.testing.assert_identical(fcst, _fcst())
    xr.testing.assert_identical(obs, _obs())


# NOT SETTLED: NaN in fcst or obs has no stated handling; should missing pairs be skipped from the mean, or should NaN propagate to the result?
