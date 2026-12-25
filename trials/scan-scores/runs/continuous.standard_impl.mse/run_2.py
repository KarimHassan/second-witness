import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import mse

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
    return xr.DataArray(np.cos(np.deg2rad(LATS)), coords={"lat": LATS}, dims=["lat"])


def _line(values, dim="x"):
    return xr.DataArray(values, coords={dim: np.arange(len(values))}, dims=[dim])


def test_default_reduces_all_dimensions():
    result = mse(_fcst(), _obs())
    assert result.dims == ()
    # t0 squares: .09+.01+.09+.36+.36+.01 = .92; t1: .25+.25+.09+.01+.04+.09 = .73
    # (.92 + .73) / 12 = .1375
    np.testing.assert_allclose(result.values, 0.1375)


def test_simple_values_with_signed_errors():
    result = mse(_line([1.0, 2.0, 3.0, 4.0]), _line([2.0, 0.0, 3.0, 7.0]))
    # ((-1)^2 + 2^2 + 0^2 + (-3)^2) / 4 = 14 / 4 = 3.5
    np.testing.assert_allclose(result.values, 3.5)


def test_perfect_forecast_is_zero():
    result = mse(_obs(), _obs())
    # every difference is 0, so the mean of squares is 0
    np.testing.assert_allclose(result.values, 0.0)


def test_swapping_fcst_and_obs_gives_same_value():
    result = mse(_obs(), _fcst())
    # (f - o)^2 == (o - f)^2, so still 1.65 / 12 = .1375
    np.testing.assert_allclose(result.values, 0.1375)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preserve_dims": ["time"]},
        {"preserve_dims": "time"},
        {"reduce_dims": ["lat", "lon"]},
    ],
)
def test_time_preserved(kwargs):
    result = mse(_fcst(), _obs(), **kwargs)
    assert result.dims == ("time",)
    # t0: .92 / 6; t1: .73 / 6
    np.testing.assert_allclose(result.values, [0.92 / 6, 0.73 / 6])


def test_reduce_single_dimension_given_as_string():
    result = mse(_fcst(), _obs(), reduce_dims="time").transpose("lat", "lon")
    # lat -35: (.09+.25)/2=.17, (.01+.25)/2=.13
    # lat -30: (.09+.09)/2=.09, (.36+.01)/2=.185
    # lat -25: (.36+.04)/2=.20, (.01+.09)/2=.05
    expected = [[0.17, 0.13], [0.09, 0.185], [0.20, 0.05]]
    np.testing.assert_allclose(result.values, expected)


def test_preserve_all_returns_pointwise_squared_errors():
    result = mse(_fcst(), _obs(), preserve_dims="all").transpose("time", "lat", "lon")
    # each element is (fcst - obs)^2
    expected = [
        [[0.09, 0.01], [0.09, 0.36], [0.36, 0.01]],
        [[0.25, 0.25], [0.09, 0.01], [0.04, 0.09]],
    ]
    np.testing.assert_allclose(result.values, expected)


def test_latitude_weights():
    result = mse(_fcst(), _obs(), weights=_lat_weights())
    # per-latitude means: .60/4=.15, .55/4=.1375, .50/4=.125
    # weights cos(35, 30, 25 deg) = .819152, .866025, .906308
    # (.819152*.15 + .866025*.1375 + .906308*.125) / 2.591485 = .137080
    w = np.cos(np.deg2rad([35, 30, 25]))
    expected = np.sum(w * np.array([0.15, 0.1375, 0.125])) / np.sum(w)
    np.testing.assert_allclose(result.values, expected)
    np.testing.assert_allclose(result.values, 0.13707961, rtol=1e-6)


def test_latitude_weights_with_time_preserved():
    result = mse(_fcst(), _obs(), weights=_lat_weights(), preserve_dims="time")
    w = np.cos(np.deg2rad([35, 30, 25]))
    # t0 per-latitude means: .10/2=.05, .45/2=.225, .37/2=.185
    # t1 per-latitude means: .50/2=.25, .10/2=.05, .13/2=.065
    expected = [
        np.sum(w * np.array([0.05, 0.225, 0.185])) / np.sum(w),
        np.sum(w * np.array([0.25, 0.05, 0.065])) / np.sum(w),
    ]
    np.testing.assert_allclose(result.values, expected)


def test_weights_are_normalised_by_their_sum():
    result = mse(_line([1.0, 2.0, 3.0]), _line([0.0, 0.0, 0.0]), weights=_line([1.0, 2.0, 5.0]))
    # (1*1 + 2*4 + 5*9) / (1+2+5) = 54 / 8 = 6.75
    np.testing.assert_allclose(result.values, 6.75)


def test_zero_weight_excludes_point():
    result = mse(_line([1.0, 2.0, 100.0]), _line([0.0, 0.0, 0.0]), weights=_line([1.0, 1.0, 0.0]))
    # (1*1 + 1*4 + 0*10000) / 2 = 2.5
    np.testing.assert_allclose(result.values, 2.5)


def test_broadcasts_obs_over_extra_forecast_dimension():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 5.0]], dims=["member", "x"], coords={"member": [0, 1], "x": [0, 1]})
    result = mse(fcst, _line([1.0, 1.0]), preserve_dims="member")
    # member 0: (0 + 1)/2 = .5; member 1: (4 + 16)/2 = 10
    np.testing.assert_allclose(result.values, [0.5, 10.0])


def test_angular_wraps_across_north():
    result = mse(_line([350.0, 10.0]), _line([10.0, 340.0]), is_angular=True)
    # circular differences 20 and 30: (400 + 900) / 2 = 650
    np.testing.assert_allclose(result.values, 650.0)


def test_angular_uses_shorter_arc():
    result = mse(_line([0.0, 90.0, 45.0]), _line([270.0, 280.0, 55.0]), is_angular=True)
    # circular differences 90, 170, 10: (8100 + 28900 + 100) / 3 = 37100 / 3
    np.testing.assert_allclose(result.values, 37100.0 / 3)


def test_angular_false_uses_plain_difference():
    result = mse(_line([350.0]), _line([10.0]), is_angular=False)
    # (350 - 10)^2 = 115600
    np.testing.assert_allclose(result.values, 115600.0)


# LOOKS WRONG: Returns says the single number is the "mean absolute error", I would expect "mean squared error", because the summary and equation square the differences.
# LOOKS WRONG: Returns says "All dimensions will be reduced. Otherwise: ..." with no condition stated, I would expect "if neither reduce_dims nor preserve_dims is given, all dimensions are reduced", because as written the two sentences do not say when each applies.

# NOT SETTLED: NaN in fcst or obs could be skipped (n counts only valid pairs) or make the mean NaN; which should mse do?
