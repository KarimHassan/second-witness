import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mean_error


TIMES = ["2024-01-01", "2024-01-02"]
LATS = [-35, -30, -25]
LONS = [140, 150]


def _grid(values):
    return xr.DataArray(
        values,
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
        dims=["time", "lat", "lon"],
    )


def _obs():
    return _grid(
        [
            [[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]],
            [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]],
        ]
    )


def _fcst():
    return _grid(
        [
            [[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]],
            [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]],
        ]
    )


def _lat_weights():
    # Latitude weights are cos(latitude)
    return xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])


def _line(values, dim="x"):
    return xr.DataArray(values, dims=[dim], coords={dim: np.arange(len(values))})


def test_simple_mean_of_errors():
    result = mean_error(_line([2.0, 4.0, 9.0]), _line([1.0, 1.0, 1.0]))
    # ((2-1) + (4-1) + (9-1)) / 3 = 12 / 3 = 4
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 4.0)


def test_under_forecast_is_negative():
    result = mean_error(_line([1.0, 2.0]), _line([4.0, 7.0]))
    # ((1-4) + (2-7)) / 2 = -8 / 2 = -4
    np.testing.assert_allclose(result.values, -4.0)


def test_opposite_errors_cancel():
    result = mean_error(_line([0.0, 10.0]), _line([5.0, 5.0]))
    # ((0-5) + (10-5)) / 2 = 0
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_perfect_forecast_is_zero():
    result = mean_error(_obs(), _obs())
    # every x_i - y_i = 0
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_grid_reduces_all_dims_by_default():
    result = mean_error(_fcst(), _obs())
    # day 1 errors: .3 - .1 - .3 + .6 + .6 - .1 = 1.0
    # day 2 errors: -.5 - .5 - .3 + .1 - .2 + .3 = -1.1
    # (1.0 - 1.1) / 12 = -0.1 / 12
    assert result.dims == ()
    np.testing.assert_allclose(result.values, -0.1 / 12)


@pytest.mark.parametrize(
    "kwargs",
    [{"preserve_dims": ["time"]}, {"reduce_dims": ["lat", "lon"]}],
)
def test_keep_time_dimension(kwargs):
    result = mean_error(_fcst(), _obs(), **kwargs)
    # day 1: 1.0 / 6; day 2: -1.1 / 6
    assert result.dims == ("time",)
    assert list(result["time"].values) == TIMES
    np.testing.assert_allclose(result.values, [1.0 / 6, -1.1 / 6])


def test_reduce_single_dimension():
    result = mean_error(_fcst(), _obs(), reduce_dims=["time"])
    # ((day 1 error) + (day 2 error)) / 2 at each (lat, lon)
    # (.3-.5)/2=-.1, (-.1-.5)/2=-.3
    # (-.3-.3)/2=-.3, (.6+.1)/2=.35
    # (.6-.2)/2=.2, (-.1+.3)/2=.1
    expected = [[-0.1, -0.3], [-0.3, 0.35], [0.2, 0.1]]
    assert set(result.dims) == {"lat", "lon"}
    np.testing.assert_allclose(result.transpose("lat", "lon").values, expected)


def test_preserve_all_returns_pointwise_errors():
    result = mean_error(_fcst(), _obs(), preserve_dims="all")
    # x_i - y_i at each point
    expected = [
        [[0.3, -0.1], [-0.3, 0.6], [0.6, -0.1]],
        [[-0.5, -0.5], [-0.3, 0.1], [-0.2, 0.3]],
    ]
    assert set(result.dims) == {"time", "lat", "lon"}
    np.testing.assert_allclose(result.transpose("time", "lat", "lon").values, expected)


def test_latitude_weighted_mean():
    result = mean_error(_fcst(), _obs(), weights=_lat_weights())
    # error sums per latitude (4 points each): -0.8, 0.1, 0.6
    # (-0.8 cos35 + 0.1 cos30 + 0.6 cos25) / (4 (cos35 + cos30 + cos25))
    # = -0.02493442 / 10.36594094 = -0.00240542
    np.testing.assert_allclose(result.values, -0.00240542, rtol=1e-5)


def test_latitude_weighted_preserving_time():
    result = mean_error(_fcst(), _obs(), weights=_lat_weights(), preserve_dims=["time"])
    c35, c30, c25 = np.cos(np.deg2rad([35, 30, 25]))
    denominator = 2 * (c35 + c30 + c25)
    # day 1 sums per latitude: 0.2, 0.3, 0.5
    # day 2 sums per latitude: -1.0, -0.2, 0.1
    expected = [
        (0.2 * c35 + 0.3 * c30 + 0.5 * c25) / denominator,
        (-1.0 * c35 - 0.2 * c30 + 0.1 * c25) / denominator,
    ]
    np.testing.assert_allclose(result.values, expected)


def test_weights_are_normalised_by_their_sum():
    result = mean_error(_line([2.0, 6.0]), _line([1.0, 1.0]), weights=_line([3.0, 1.0]))
    # (3*1 + 1*5) / (3 + 1) = 8 / 4 = 2
    np.testing.assert_allclose(result.values, 2.0)


def test_constant_weights_match_unweighted():
    weights = xr.full_like(_obs(), 7.0)
    result = mean_error(_fcst(), _obs(), weights=weights)
    # 7 * (-0.1) / (7 * 12) = -0.1 / 12
    np.testing.assert_allclose(result.values, -0.1 / 12)


def test_zero_weight_excludes_point():
    result = mean_error(
        _line([3.0, 100.0, 7.0]), _line([1.0, 0.0, 1.0]), weights=_line([1.0, 0.0, 1.0])
    )
    # (1*2 + 0*100 + 1*6) / 2 = 4
    np.testing.assert_allclose(result.values, 4.0)


def test_observation_broadcasts_over_forecast_dimension():
    fcst = xr.DataArray([[1.0, 2.0], [5.0, 8.0]], dims=["member", "x"])
    obs = xr.DataArray([1.0, 4.0], dims=["x"])
    result = mean_error(fcst, obs, preserve_dims=["member"])
    # member 0: (0 + -2) / 2 = -1; member 1: (4 + 4) / 2 = 4
    assert result.dims == ("member",)
    np.testing.assert_allclose(result.values, [-1.0, 4.0])


def test_inputs_are_not_modified():
    fcst, obs, weights = _fcst(), _obs(), _lat_weights()
    mean_error(fcst, obs, weights=weights)
    xr.testing.assert_identical(fcst, _fcst())
    xr.testing.assert_identical(obs, _obs())
    xr.testing.assert_identical(weights, _lat_weights())


# NOT SETTLED: NaN in fcst or obs is not addressed, so should the mean skip incomplete pairs (N counts only valid pairs) or return NaN?
