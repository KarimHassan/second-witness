import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mean_error

TIMES = ["2024-01-01", "2024-01-02"]
LATS = [-35, -30, -25]
LONS = [140, 150]


def make(values):
    return xr.DataArray(
        values,
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
        dims=["time", "lat", "lon"],
    )


@pytest.fixture
def fcst():
    return make(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ]
    )


@pytest.fixture
def obs():
    return make(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ]
    )


# fcst - obs for the fixtures:
# time 0: [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]]
# time 1: [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]]
ERRORS = [
    [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
    [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
]


def check(result, expected, dims):
    assert set(result.dims) == set(dims)
    np.testing.assert_allclose(
        result.transpose(*dims).values, np.asarray(expected), rtol=0, atol=1e-10
    )


def test_default_reduces_all_dimensions(fcst, obs):
    # time sums: 1.0 and -1.1; (1.0 - 1.1) / 12 = -0.1 / 12
    check(mean_error(fcst, obs), -0.1 / 12, [])


def test_sign_is_forecast_minus_observation():
    fcst = xr.DataArray([5.0, 7.0], dims=["x"])
    obs = xr.DataArray([1.0, 2.0], dims=["x"])
    # ((5 - 1) + (7 - 2)) / 2 = 4.5
    check(mean_error(fcst, obs), 4.5, [])
    # ((1 - 5) + (2 - 7)) / 2 = -4.5
    check(mean_error(obs, fcst), -4.5, [])


def test_opposite_errors_cancel():
    fcst = xr.DataArray([3.0, -1.0], dims=["x"])
    obs = xr.DataArray([1.0, 1.0], dims=["x"])
    # ((3 - 1) + (-1 - 1)) / 2 = 0
    check(mean_error(fcst, obs), 0.0, [])


def test_perfect_forecast_is_zero(obs):
    # every x_i - y_i = 0
    check(mean_error(obs, obs), 0.0, [])


def test_preserve_time(fcst, obs):
    # [1.0 / 6, -1.1 / 6]
    result = mean_error(fcst, obs, preserve_dims=["time"])
    check(result, [1.0 / 6, -1.1 / 6], ["time"])
    assert list(result["time"].values) == TIMES


def test_reduce_time(fcst, obs):
    # pointwise (time0 + time1) / 2:
    # [(0.3-0.5)/2, (-0.1-0.5)/2] = [-0.1, -0.3]
    # [(-0.3-0.3)/2, (0.6+0.1)/2] = [-0.3, 0.35]
    # [(0.6-0.2)/2, (-0.1+0.3)/2] = [0.2, 0.1]
    result = mean_error(fcst, obs, reduce_dims=["time"])
    check(result, [[-0.1, -0.3], [-0.3, 0.35], [0.2, 0.1]], ["lat", "lon"])


def test_reduce_dims_accepts_single_string(fcst, obs):
    # lat means per (time, lon):
    # t0: (0.3-0.3+0.6)/3 = 0.2 ; (-0.1+0.6-0.1)/3 = 0.4/3
    # t1: (-0.5-0.3-0.2)/3 = -1/3 ; (-0.5+0.1+0.3)/3 = -0.1/3
    result = mean_error(fcst, obs, reduce_dims="lat")
    check(result, [[0.2, 0.4 / 3], [-1.0 / 3, -0.1 / 3]], ["time", "lon"])


def test_preserve_all_gives_pointwise_signed_errors(fcst, obs):
    result = mean_error(fcst, obs, preserve_dims="all")
    check(result, ERRORS, ["time", "lat", "lon"])


def test_latitude_weights(fcst, obs):
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    # error sums per lat over time and lon: [-0.8, 0.1, 0.6]
    # sum(w * e) / sum(w), each lat weight applying to 4 points
    w35, w30, w25 = np.cos(np.deg2rad([35, 30, 25]))
    expected = (-0.8 * w35 + 0.1 * w30 + 0.6 * w25) / (4 * (w35 + w30 + w25))
    check(mean_error(fcst, obs, weights=weights), expected, [])


def test_weights_normalised_by_their_sum():
    fcst = xr.DataArray([2.0, 5.0, 10.0], dims=["x"])
    obs = xr.DataArray([1.0, 3.0, 4.0], dims=["x"])
    weights = xr.DataArray([1.0, 2.0, 3.0], dims=["x"])
    # errors [1, 2, 6]; (1*1 + 2*2 + 3*6) / (1+2+3) = 23 / 6
    check(mean_error(fcst, obs, weights=weights), 23.0 / 6, [])


def test_zero_weight_excludes_point():
    fcst = xr.DataArray([2.0, 100.0], dims=["x"])
    obs = xr.DataArray([1.0, 0.0], dims=["x"])
    weights = xr.DataArray([1.0, 0.0], dims=["x"])
    # (1*1 + 0*100) / (1 + 0) = 1
    check(mean_error(fcst, obs, weights=weights), 1.0, [])


def test_weights_with_preserved_dimension(fcst, obs):
    weights = xr.DataArray([1.0, 2.0, 1.0], coords={"lat": LATS}, dims=["lat"])
    # lat sums over lon: t0 = [0.2, 0.3, 0.5], t1 = [-1.0, -0.2, 0.1]
    # denominator = 2 lons * (1+2+1) = 8
    # t0: (0.2 + 2*0.3 + 0.5) / 8 = 1.3 / 8
    # t1: (-1.0 - 2*0.2 + 0.1) / 8 = -1.3 / 8
    result = mean_error(fcst, obs, preserve_dims="time", weights=weights)
    check(result, [1.3 / 8, -1.3 / 8], ["time"])


def test_broadcasts_forecast_against_observation():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 6.0]], dims=["member", "x"])
    obs = xr.DataArray([1.0, 1.0], dims=["x"])
    # errors: member 0 = [0, 1], member 1 = [2, 5]
    # per member: [(0+1)/2, (2+5)/2] = [0.5, 3.5]
    check(mean_error(fcst, obs, preserve_dims="member"), [0.5, 3.5], ["member"])


def test_inputs_are_not_modified(fcst, obs):
    fcst_before = fcst.copy(deep=True)
    obs_before = obs.copy(deep=True)
    mean_error(fcst, obs)
    xr.testing.assert_identical(fcst, fcst_before)
    xr.testing.assert_identical(obs, obs_before)


# NOT SETTLED: NaN in fcst or obs, should the point be left out of N and the mean, or should the result be NaN?
# NOT SETTLED: fcst and obs whose coordinate labels only partly overlap, should the score use just the shared labels or reject the inputs when preserve_dims is not 'all'?
