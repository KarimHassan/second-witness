import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mae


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


def _lat_weights():
    lats = [-35, -30, -25]
    return xr.DataArray(np.cos(np.deg2rad(lats)), coords={"lat": lats}, dims=["lat"])


def _line(values):
    return xr.DataArray(values, coords={"x": np.arange(len(values))}, dims=["x"])


def test_reduces_all_dimensions_by_default():
    fcst, obs = _example()
    result = mae(fcst, obs)
    assert result.dims == ()
    # time 0: .3+.1+.3+.6+.6+.1 = 2.0; time 1: .5+.5+.3+.1+.2+.3 = 1.9
    # (2.0 + 1.9) / 12 = 0.325
    np.testing.assert_allclose(result.values, 0.325)


def test_errors_do_not_cancel_by_sign():
    # (|-2| + |2| + |-4| + |4|) / 4 = 12 / 4 = 3
    result = mae(_line([-2.0, 2.0, -4.0, 4.0]), _line([0.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(result.values, 3.0)


def test_perfect_forecast_scores_zero():
    fcst, _ = _example()
    # every |f - f| = 0
    np.testing.assert_allclose(mae(fcst, fcst).values, 0.0)


def test_symmetric_in_fcst_and_obs():
    fcst, obs = _example()
    # |f - o| = |o - f|, so both orders give 3.9 / 12 = 0.325
    np.testing.assert_allclose(mae(obs, fcst).values, 0.325)


def test_preserve_dims():
    fcst, obs = _example()
    result = mae(fcst, obs, preserve_dims=["time"])
    assert result.dims == ("time",)
    # 2.0 / 6 = 0.333...; 1.9 / 6 = 0.31666...
    np.testing.assert_allclose(result.values, [2.0 / 6, 1.9 / 6])


def test_reduce_dims():
    fcst, obs = _example()
    result = mae(fcst, obs, reduce_dims=["time", "lon"])
    assert result.dims == ("lat",)
    # lat -35: (.3+.1+.5+.5)/4 = 1.4/4 = 0.35
    # lat -30: (.3+.6+.3+.1)/4 = 1.3/4 = 0.325
    # lat -25: (.6+.1+.2+.3)/4 = 1.2/4 = 0.3
    np.testing.assert_allclose(result.values, [0.35, 0.325, 0.3])


def test_preserve_all_gives_pointwise_absolute_error():
    fcst, obs = _example()
    result = mae(fcst, obs, preserve_dims="all")
    assert set(result.dims) == {"time", "lat", "lon"}
    # |fcst - obs| element by element
    expected = [
        [[0.3, 0.1], [0.3, 0.6], [0.6, 0.1]],
        [[0.5, 0.5], [0.3, 0.1], [0.2, 0.3]],
    ]
    np.testing.assert_allclose(result.transpose("time", "lat", "lon").values, expected)


def test_latitude_weighted_example():
    fcst, obs = _example()
    result = mae(fcst, obs, weights=_lat_weights())
    # (1.4 cos35 + 1.3 cos30 + 1.2 cos25) / (4 (cos35 + cos30 + cos25))
    # = 3.3602152 / 10.3659409 = 0.3241592
    np.testing.assert_allclose(result.values, 0.32415921, rtol=1e-7)


def test_weights_are_normalised_by_their_sum():
    fcst = _line([1.0, 2.0, 6.0])
    obs = _line([0.0, 0.0, 0.0])
    weights = _line([1.0, 3.0, 0.0])
    # (1*1 + 3*2 + 0*6) / (1 + 3 + 0) = 7 / 4 = 1.75
    np.testing.assert_allclose(mae(fcst, obs, weights=weights).values, 1.75)


def test_weighted_with_preserved_dimension():
    fcst, obs = _example()
    weights = xr.DataArray([1.0, 3.0], coords={"lon": [140, 150]}, dims=["lon"])
    result = mae(fcst, obs, weights=weights, preserve_dims=["time"])
    # time 0: lon 140 sum = .3+.3+.6 = 1.2; lon 150 sum = .1+.6+.1 = 0.8
    #         (1.2 + 3*0.8) / (3*(1+3)) = 3.6 / 12 = 0.3
    # time 1: lon 140 sum = .5+.3+.2 = 1.0; lon 150 sum = .5+.1+.3 = 0.9
    #         (1.0 + 3*0.9) / 12 = 3.7 / 12
    np.testing.assert_allclose(result.values, [0.3, 3.7 / 12])


def test_broadcasts_obs_against_fcst():
    fcst = xr.DataArray(
        [[1.0, 2.0], [3.0, 5.0]],
        coords={"t": [0, 1], "x": [0, 1]},
        dims=["t", "x"],
    )
    obs = _line([2.0, 2.0])
    # (|1-2| + |2-2| + |3-2| + |5-2|) / 4 = 5 / 4 = 1.25
    np.testing.assert_allclose(mae(fcst, obs).values, 1.25)


@pytest.mark.parametrize(
    "fcst_angle, obs_angle, expected",
    [
        (350.0, 10.0, 20.0),  # min(340, 360-340) = 20
        (10.0, 350.0, 20.0),  # min(340, 360-340) = 20
        (90.0, 0.0, 90.0),  # min(90, 270) = 90
        (0.0, 180.0, 180.0),  # min(180, 180) = 180
        (30.0, 300.0, 90.0),  # min(270, 90) = 90
    ],
)
def test_angular_uses_shortest_circular_difference(fcst_angle, obs_angle, expected):
    result = mae(_line([fcst_angle]), _line([obs_angle]), is_angular=True)
    np.testing.assert_allclose(result.values, expected)


def test_angular_mean():
    fcst = _line([350.0, 90.0, 180.0])
    obs = _line([10.0, 60.0, 170.0])
    # (20 + 30 + 10) / 3 = 20
    np.testing.assert_allclose(mae(fcst, obs, is_angular=True).values, 20.0)


def test_non_angular_does_not_wrap():
    # |350 - 10| = 340
    np.testing.assert_allclose(mae(_line([350.0]), _line([10.0])).values, 340.0)


# NOT SETTLED: NaN in fcst or obs may be skipped (n counts only valid pairs) or may make the score NaN; which should mae do?
