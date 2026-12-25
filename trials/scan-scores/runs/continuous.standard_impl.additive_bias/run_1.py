import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import additive_bias

LATS = [-35, -30, -25]
TIMES = ["2024-01-01", "2024-01-02"]
LONS = [140, 150]


def _make(values):
    return xr.DataArray(
        values,
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
        dims=["time", "lat", "lon"],
    )


@pytest.fixture
def fcst():
    return _make(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ]
    )


@pytest.fixture
def obs():
    return _make(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ]
    )


# fcst - obs:
# time 1: [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]]
# time 2: [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]]


def test_mean_over_all_dims(fcst, obs):
    result = additive_bias(fcst, obs)
    assert result.dims == ()
    # (1.0 + -1.1) / 12 = -0.1 / 12
    np.testing.assert_allclose(result.values, -0.1 / 12)


def test_preserve_time(fcst, obs):
    result = additive_bias(fcst, obs, preserve_dims=["time"])
    assert result.dims == ("time",)
    assert list(result.time.values) == TIMES
    # time 1: 1.0 / 6; time 2: -1.1 / 6
    np.testing.assert_allclose(result.values, [1.0 / 6, -1.1 / 6])


def test_reduce_time_and_lon(fcst, obs):
    result = additive_bias(fcst, obs, reduce_dims=["time", "lon"])
    assert result.dims == ("lat",)
    # lat -35: (0.3 - 0.1 - 0.5 - 0.5) / 4 = -0.8 / 4 = -0.2
    # lat -30: (-0.3 + 0.6 - 0.3 + 0.1) / 4 = 0.1 / 4 = 0.025
    # lat -25: (0.6 - 0.1 - 0.2 + 0.3) / 4 = 0.6 / 4 = 0.15
    np.testing.assert_allclose(result.values, [-0.2, 0.025, 0.15])


def test_reduce_dims_as_string(fcst, obs):
    result = additive_bias(fcst, obs, reduce_dims="time").transpose("lat", "lon")
    # each cell: (time 1 error + time 2 error) / 2
    # (0.3-0.5)/2=-0.1, (-0.1-0.5)/2=-0.3
    # (-0.3-0.3)/2=-0.3, (0.6+0.1)/2=0.35
    # (0.6-0.2)/2=0.2, (-0.1+0.3)/2=0.1
    np.testing.assert_allclose(result.values, [[-0.1, -0.3], [-0.3, 0.35], [0.2, 0.1]])


def test_preserve_all(fcst, obs):
    result = additive_bias(fcst, obs, preserve_dims="all").transpose("time", "lat", "lon")
    # pointwise fcst - obs
    expected = [
        [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
        [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
    ]
    np.testing.assert_allclose(result.values, expected)


def test_latitude_weights(fcst, obs):
    w = np.cos(np.deg2rad(LATS))
    weights = xr.DataArray(w, coords={"lat": LATS}, dims=["lat"])
    result = additive_bias(fcst, obs, weights=weights)
    # per-latitude error sums: -0.8, 0.1, 0.6; each latitude has 4 points
    # sum(w * error) / sum(w) = (-0.8*w0 + 0.1*w1 + 0.6*w2) / (4 * (w0+w1+w2))
    expected = (-0.8 * w[0] + 0.1 * w[1] + 0.6 * w[2]) / (4 * w.sum())
    np.testing.assert_allclose(result.values, expected)
    # documented example value
    np.testing.assert_allclose(result.values, -0.00240542, atol=5e-9)


def test_weights_with_preserved_dim():
    fcst = xr.DataArray([[2.0, 5.0], [1.0, 1.0]], dims=["t", "x"])
    obs = xr.DataArray([[1.0, 2.0], [3.0, 0.0]], dims=["t", "x"])
    weights = xr.DataArray([1.0, 3.0], dims=["x"])
    result = additive_bias(fcst, obs, preserve_dims="t", weights=weights)
    # t0: (1*1 + 3*3) / 4 = 2.5
    # t1: (1*-2 + 3*1) / 4 = 0.25
    np.testing.assert_allclose(result.values, [2.5, 0.25])


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([4.0, 100.0, 8.0], dims=["x"])
    obs = xr.DataArray([1.0, 0.0, 3.0], dims=["x"])
    weights = xr.DataArray([1.0, 0.0, 1.0], dims=["x"])
    result = additive_bias(fcst, obs, weights=weights)
    # (3 + 5) / 2 = 4
    np.testing.assert_allclose(result.values, 4.0)


def test_perfect_forecast(obs):
    result = additive_bias(obs, obs)
    # every error is 0
    np.testing.assert_allclose(result.values, 0.0)


def test_sign_is_forecast_minus_obs():
    fcst = xr.DataArray([1.0, 2.0], dims=["x"])
    obs = xr.DataArray([4.0, 7.0], dims=["x"])
    # ((1-4) + (2-7)) / 2 = -4
    np.testing.assert_allclose(additive_bias(fcst, obs).values, -4.0)
    # ((4-1) + (7-2)) / 2 = 4
    np.testing.assert_allclose(additive_bias(obs, fcst).values, 4.0)


def test_broadcasts_obs_against_extra_forecast_dim():
    fcst = xr.DataArray([[1.0, 2.0], [5.0, 8.0]], dims=["member", "x"])
    obs = xr.DataArray([1.0, 3.0], dims=["x"])
    result = additive_bias(fcst, obs, preserve_dims="member")
    # member 0: (0 + -1) / 2 = -0.5; member 1: (4 + 5) / 2 = 4.5
    np.testing.assert_allclose(result.values, [-0.5, 4.5])


def test_dataset_inputs():
    fcst = xr.Dataset({"a": ("x", [2.0, 4.0]), "b": ("x", [0.0, 1.0])})
    obs = xr.Dataset({"a": ("x", [1.0, 1.0]), "b": ("x", [3.0, 2.0])})
    result = additive_bias(fcst, obs)
    # a: (1 + 3) / 2 = 2; b: (-3 + -1) / 2 = -2
    np.testing.assert_allclose(result["a"].values, 2.0)
    np.testing.assert_allclose(result["b"].values, -2.0)


# NOT SETTLED: a NaN in fcst or obs could be skipped (mean of the remaining pairs) or propagated to the result, so which should happen?
