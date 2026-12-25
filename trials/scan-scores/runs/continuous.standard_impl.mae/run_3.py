import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mae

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


# Absolute errors |fcst - obs|:
# time 0: [[0.3, 0.1], [0.3, 0.6], [0.6, 0.1]]
# time 1: [[0.5, 0.5], [0.3, 0.1], [0.2, 0.3]]
ERRORS = [
    [[0.3, 0.1], [0.3, 0.6], [0.6, 0.1]],
    [[0.5, 0.5], [0.3, 0.1], [0.2, 0.3]],
]


def test_default_reduces_all_dimensions():
    result = mae(_fcst(), _obs())
    assert result.dims == ()
    # (2.0 + 1.9) / 12 = 0.325
    np.testing.assert_allclose(result.values, 0.325)


def test_preserve_time():
    result = mae(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    # time 0: 2.0 / 6; time 1: 1.9 / 6
    np.testing.assert_allclose(result.values, [2.0 / 6, 1.9 / 6])


def test_reduce_time_and_lon():
    result = mae(_fcst(), _obs(), reduce_dims=["time", "lon"])
    assert result.dims == ("lat",)
    # lat -35: (0.3+0.1+0.5+0.5)/4 = 0.35
    # lat -30: (0.3+0.6+0.3+0.1)/4 = 0.325
    # lat -25: (0.6+0.1+0.2+0.3)/4 = 0.30
    np.testing.assert_allclose(result.values, [0.35, 0.325, 0.30])


def test_preserve_all_gives_pointwise_absolute_error():
    result = mae(_fcst(), _obs(), preserve_dims="all")
    assert set(result.dims) == {"time", "lat", "lon"}
    # each value is |fcst - obs|, listed in ERRORS
    np.testing.assert_allclose(result.transpose("time", "lat", "lon").values, ERRORS)


def test_latitude_weights():
    weights = xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])
    result = mae(_fcst(), _obs(), weights=weights)
    # per-latitude error sums: 1.4, 1.3, 1.2 (4 points each)
    # (1.4 cos35 + 1.3 cos30 + 1.2 cos25) / (4 (cos35 + cos30 + cos25))
    # = 3.360215 / 10.365941 = 0.32415921
    np.testing.assert_allclose(result.values, 0.32415921, rtol=1e-7)


def test_zero_weight_excludes_points():
    weights = xr.DataArray([1.0, 0.0, 3.0], coords={"lat": LATS}, dims=["lat"])
    result = mae(_fcst(), _obs(), weights=weights)
    # (1*1.4 + 0*1.3 + 3*1.2) / (4 * (1 + 0 + 3)) = 5.0 / 16 = 0.3125
    np.testing.assert_allclose(result.values, 0.3125)


def test_constant_weights_do_not_change_result():
    weights = xr.DataArray([7.0, 7.0, 7.0], coords={"lat": LATS}, dims=["lat"])
    result = mae(_fcst(), _obs(), weights=weights)
    # equal weights cancel, leaving 3.9 / 12 = 0.325
    np.testing.assert_allclose(result.values, 0.325)


def test_errors_of_opposite_sign_do_not_cancel():
    fcst = xr.DataArray([1.0, 5.0], dims=["x"])
    obs = xr.DataArray([3.0, 3.0], dims=["x"])
    # (|-2| + |2|) / 2 = 2
    np.testing.assert_allclose(mae(fcst, obs).values, 2.0)


def test_broadcasts_obs_over_extra_forecast_dimension():
    fcst = xr.DataArray([[1.0, 2.0], [5.0, 8.0]], dims=["member", "x"])
    obs = xr.DataArray([2.0, 4.0], dims=["x"])
    result = mae(fcst, obs, preserve_dims=["member"])
    # member 0: (1 + 2) / 2 = 1.5; member 1: (3 + 4) / 2 = 3.5
    np.testing.assert_allclose(result.values, [1.5, 3.5])


@pytest.mark.parametrize(
    "fcst_angle, obs_angle, expected",
    [
        (350.0, 10.0, 20.0),  # 360 - |350 - 10| = 20
        (10.0, 350.0, 20.0),  # symmetric: 20
        (90.0, 60.0, 30.0),  # |90 - 60| = 30
        (0.0, 180.0, 180.0),  # opposite directions: 180
        (0.0, 270.0, 90.0),  # 360 - 270 = 90
        (0.0, 360.0, 0.0),  # same direction: 0
    ],
)
def test_angular_difference(fcst_angle, obs_angle, expected):
    fcst = xr.DataArray([fcst_angle], dims=["x"])
    obs = xr.DataArray([obs_angle], dims=["x"])
    np.testing.assert_allclose(mae(fcst, obs, is_angular=True).values, expected)


def test_angular_mean():
    fcst = xr.DataArray([350.0, 90.0], dims=["x"])
    obs = xr.DataArray([10.0, 50.0], dims=["x"])
    # (20 + 40) / 2 = 30
    np.testing.assert_allclose(mae(fcst, obs, is_angular=True).values, 30.0)


def test_non_angular_does_not_wrap():
    fcst = xr.DataArray([350.0], dims=["x"])
    obs = xr.DataArray([10.0], dims=["x"])
    # |350 - 10| = 340
    np.testing.assert_allclose(mae(fcst, obs).values, 340.0)


# NOT SETTLED: the treatment of NaN in fcst or obs is not stated; should missing pairs be skipped in the mean, or should NaN propagate to the result?
