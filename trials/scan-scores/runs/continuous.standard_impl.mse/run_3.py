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


def _line(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim], coords={dim: np.arange(len(values))})


def test_basic_mean_of_squared_errors():
    # errors: -1, 0, 3; squares: 1, 0, 9; mean = 10/3
    result = mse(_line([1, 2, 6]), _line([2, 2, 3]))
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 10 / 3)


def test_perfect_forecast_is_zero():
    # all errors are 0, so the mean is 0
    np.testing.assert_allclose(mse(_obs(), _obs()).values, 0.0)


def test_symmetric_in_forecast_and_observation():
    # (f - o)^2 == (o - f)^2; total = 1.65, n = 12, mean = 0.1375
    np.testing.assert_allclose(mse(_obs(), _fcst()).values, 0.1375)


def test_documented_example_all_dims():
    # time 0: .09+.01+.09+.36+.36+.01 = .92
    # time 1: .25+.25+.09+.01+.04+.09 = .73
    # (.92+.73)/12 = .1375
    np.testing.assert_allclose(mse(_fcst(), _obs()).values, 0.1375)


def test_preserve_dims_time():
    # .92/6 and .73/6
    result = mse(_fcst(), _obs(), preserve_dims=["time"])
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.92 / 6, 0.73 / 6])


def test_reduce_dims_matches_complementary_preserve():
    # reducing lat and lon leaves time: .92/6 and .73/6
    result = mse(_fcst(), _obs(), reduce_dims=["lat", "lon"])
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.92 / 6, 0.73 / 6])


def test_reduce_dims_single_string():
    fcst = xr.DataArray([[1.0, 3.0], [5.0, 7.0]], dims=["a", "b"])
    obs = xr.DataArray([[0.0, 0.0], [0.0, 0.0]], dims=["a", "b"])
    # reduce b: (1+9)/2 = 5, (25+49)/2 = 37
    result = mse(fcst, obs, reduce_dims="b")
    assert result.dims == ("a",)
    np.testing.assert_allclose(result.values, [5.0, 37.0])


def test_preserve_all_gives_pointwise_squared_error():
    # squared errors: (1-4)^2 = 9, (2-2)^2 = 0, (5-3)^2 = 4
    result = mse(_line([1, 2, 5]), _line([4, 2, 3]), preserve_dims="all")
    assert result.dims == ("x",)
    np.testing.assert_allclose(result.values, [9.0, 0.0, 4.0])


def test_broadcasts_observation_over_extra_forecast_dim():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=["member", "x"])
    obs = xr.DataArray([1.0, 1.0], dims=["x"])
    # squares: 0, 1, 4, 9; mean = 14/4
    np.testing.assert_allclose(mse(fcst, obs).values, 14 / 4)


def test_documented_latitude_weighted_example():
    w = np.cos(np.deg2rad(LATS))
    weights = xr.DataArray(w, coords={"lat": LATS}, dims=["lat"])
    # sum of squares per latitude (4 points each): .60, .55, .50
    # weighted mean = (.60*w0 + .55*w1 + .50*w2) / (4*(w0+w1+w2)) = 0.13707961
    expected = (0.60 * w[0] + 0.55 * w[1] + 0.50 * w[2]) / (4 * w.sum())
    result = mse(_fcst(), _obs(), weights=weights)
    np.testing.assert_allclose(result.values, expected)
    np.testing.assert_allclose(result.values, 0.13707961, rtol=1e-6)


def test_weights_are_normalised_by_their_sum():
    weights = _line([3, 1, 0])
    # squares: 1, 4, 100; (3*1 + 1*4 + 0*100) / (3+1+0) = 7/4
    result = mse(_line([1, 2, 10]), _line([0, 0, 0]), weights=weights)
    np.testing.assert_allclose(result.values, 7 / 4)


def test_constant_weights_do_not_change_result():
    weights = _line([5, 5, 5])
    # (1+4+9)/3 = 14/3
    result = mse(_line([1, 2, 3]), _line([0, 0, 0]), weights=weights)
    np.testing.assert_allclose(result.values, 14 / 3)


@pytest.mark.parametrize(
    "fcst, obs, expected",
    [
        (350.0, 10.0, 400.0),  # shortest difference 20 deg; 20^2 = 400
        (10.0, 350.0, 400.0),  # same pair reversed; 20^2 = 400
        (90.0, 60.0, 900.0),  # no wrap; 30^2 = 900
        (0.0, 180.0, 32400.0),  # opposite directions; 180^2 = 32400
        (0.0, 360.0, 0.0),  # same direction; 0^2 = 0
        (0.0, 270.0, 8100.0),  # shortest difference 90 deg; 90^2 = 8100
    ],
)
def test_angular_uses_shortest_difference(fcst, obs, expected):
    result = mse(_line([fcst]), _line([obs]), is_angular=True)
    np.testing.assert_allclose(result.values, expected, atol=1e-8)


def test_angular_mean_over_points():
    # shortest differences: 20, 30; (400+900)/2 = 650
    result = mse(_line([350, 100]), _line([10, 70]), is_angular=True)
    np.testing.assert_allclose(result.values, 650.0)


def test_non_angular_does_not_wrap():
    # 350 - 10 = 340; 340^2 = 115600
    np.testing.assert_allclose(mse(_line([350]), _line([10])).values, 115600.0)


# LOOKS WRONG: "Returns" says the single number is the "mean absolute error", I would expect "mean squared error", because the function name, summary and equation all square the differences.
# LOOKS WRONG: "Returns" says "All dimensions will be reduced. Otherwise: ...", I would expect this to say all dimensions are reduced only when neither reduce_dims nor preserve_dims is given, because the "Otherwise" has no stated condition.

# NOT SETTLED: NaN in fcst or obs could be skipped (mean over the valid pairs) or propagated to the result; which should mse do?
