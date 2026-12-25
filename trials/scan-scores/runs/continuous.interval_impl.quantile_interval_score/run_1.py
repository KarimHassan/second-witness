import numpy as np
import pytest
import xarray as xr

from scores.continuous.interval_impl import quantile_interval_score

NAMES = ("interval_width_penalty", "overprediction_penalty", "underprediction_penalty", "total")


def _grid(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["time", "station"],
        coords={"time": [1, 2], "station": ["a", "b"]},
    )


def _line(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"], coords={"x": np.arange(len(values))})


def _case():
    # width = [[5-1, 8-2], [7-3, 10-4]] = [[4, 6], [4, 6]]
    # over = [[(1-0)/0.25, 0], [0, (4-1)/0.25]] = [[4, 0], [0, 12]]
    # under = [[0, (9-8)/(1-0.75)], [0, 0]] = [[0, 4], [0, 0]]
    # total = [[8, 10], [4, 18]]
    return _grid([[1, 2], [3, 4]]), _grid([[5, 8], [7, 10]]), _grid([[0, 9], [5, 1]])


def _check(result, width, over, under, total):
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)
    for name, expected in zip(NAMES, (width, over, under, total)):
        np.testing.assert_allclose(result[name].values, expected, rtol=1e-12, atol=1e-12)


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    dims = ["time", "location"]
    lower = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], coords=coords, dims=dims)
    upper = xr.DataArray([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]], coords=coords, dims=dims)
    obs = xr.DataArray([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]], coords=coords, dims=dims)
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6)
    # width = (0.2 + 5 + 0 + 0.4 + 7 + 19)/6 = 31.6/6
    # over = ((6.5 - 4.5)/0.1)/6 = 20/6
    # under = ((0.4 - 0.3) + (0.1 - 0))/0.4/6 = 0.5/6
    # total = (31.6 + 20 + 0.5)/6 = 52.1/6
    _check(result, 31.6 / 6, 20 / 6, 0.5 / 6, 52.1 / 6)


def test_each_position_of_obs_pointwise():
    result = quantile_interval_score(
        _line([2, 2, 2]), _line([6, 6, 6]), _line([0, 4, 9]), 0.2, 0.7, preserve_dims="all"
    )
    # width = 6 - 2 = 4
    # over = (2 - 0)/0.2 = 10 at first point
    # under = (9 - 6)/(1 - 0.7) = 10 at last point
    # total = [4+10, 4, 4+10]
    _check(result, [4, 4, 4], [10, 0, 0], [0, 0, 10], [14, 4, 14])


def test_default_reduces_all_dims():
    result = quantile_interval_score(*_case(), 0.25, 0.75)
    # width = (4+6+4+6)/4 = 5; over = (4+12)/4 = 4; under = 4/4 = 1; total = 10
    _check(result, 5, 4, 1, 10)
    assert result["total"].dims == ()


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "all"}, {"reduce_dims": ["time", "station"]}])
def test_reduce_all_dims_explicitly(kwargs):
    result = quantile_interval_score(*_case(), 0.25, 0.75, **kwargs)
    # same arithmetic as the default: 5, 4, 1, 10
    _check(result, 5, 4, 1, 10)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_station_preserved(kwargs):
    result = quantile_interval_score(*_case(), 0.25, 0.75, **kwargs)
    assert result["total"].dims == ("station",)
    # width = [(4+4)/2, (6+6)/2]; over = [(4+0)/2, (0+12)/2]
    # under = [0, (4+0)/2]; total = [(8+4)/2, (10+18)/2]
    _check(result, [4, 6], [2, 6], [0, 2], [6, 14])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "station"}, {"preserve_dims": "time"}])
def test_time_preserved(kwargs):
    result = quantile_interval_score(*_case(), 0.25, 0.75, **kwargs)
    assert result["total"].dims == ("time",)
    # width = [(4+6)/2, (4+6)/2]; over = [(4+0)/2, (0+12)/2]
    # under = [(0+4)/2, 0]; total = [(8+10)/2, (4+18)/2]
    _check(result, [5, 5], [2, 6], [2, 0], [9, 11])


def test_preserve_all():
    result = quantile_interval_score(*_case(), 0.25, 0.75, preserve_dims="all").transpose("time", "station")
    # pointwise values derived in _case
    _check(result, [[4, 6], [4, 6]], [[4, 0], [0, 12]], [[0, 4], [0, 0]], [[8, 10], [4, 18]])


def test_one_dimensional_weights_station_preserved():
    weights = xr.DataArray([3.0, 1.0], dims=["time"], coords={"time": [1, 2]})
    result = quantile_interval_score(*_case(), 0.25, 0.75, preserve_dims="station", weights=weights)
    # weighted mean over time = (3*t1 + 1*t2)/4
    # width = [4, 6]; over = [(3*4)/4, 12/4] = [3, 3]
    # under = [0, (3*4)/4] = [0, 3]; total = [7, 12]
    _check(result, [4, 6], [3, 3], [0, 3], [7, 12])


def test_two_dimensional_weights():
    weights = _grid([[1, 0], [0, 3]])
    result = quantile_interval_score(*_case(), 0.25, 0.75, weights=weights)
    # width = (1*4 + 3*6)/4 = 5.5; over = (1*4 + 3*12)/4 = 10
    # under = 0; total = (1*8 + 3*18)/4 = 15.5
    _check(result, 5.5, 10, 0, 15.5)


def test_obs_on_bounds_has_no_penalty():
    result = quantile_interval_score(
        _line([2, 2]), _line([6, 6]), _line([2, 6]), 0.1, 0.9, preserve_dims="all"
    )
    # indicators are strict, and the differences are zero: only width 6 - 2 = 4
    _check(result, [4, 4], [0, 0], [0, 0], [4, 4])


def test_zero_width_interval_is_valid():
    result = quantile_interval_score(
        _line([5, 5]), _line([5, 5]), _line([3, 8]), 0.25, 0.8, preserve_dims="all"
    )
    # over = (5 - 3)/0.25 = 8; under = (8 - 5)/0.2 = 15
    _check(result, [0, 0], [8, 0], [0, 15], [8, 15])


def test_central_interval_matches_two_over_alpha_form():
    # central 80% interval: alpha = 0.2, penalty factor 2/alpha = 10
    result = quantile_interval_score(
        _line([-3, -3]), _line([1, 1]), _line([-4.5, 3]), 0.1, 0.9, preserve_dims="all"
    )
    # width = 4; over = 10*1.5 = 15; under = 10*2 = 20
    _check(result, [4, 4], [15, 0], [0, 20], [19, 24])


@pytest.mark.parametrize(
    "lower_level, upper_level",
    [(0.0, 0.5), (0.5, 1.0), (-0.1, 0.5), (0.5, 1.1), (0.7, 0.3), (0.5, 0.5)],
)
def test_invalid_levels_raise(lower_level, upper_level):
    with pytest.raises(ValueError):
        quantile_interval_score(_line([1]), _line([2]), _line([1.5]), lower_level, upper_level)


def test_any_crossed_interval_raises():
    with pytest.raises(ValueError):
        quantile_interval_score(_line([1, 4]), _line([2, 3]), _line([1.5, 3.5]), 0.1, 0.9)


def test_both_reduce_and_preserve_dims_raises():
    with pytest.raises(Exception):
        quantile_interval_score(*_case(), 0.25, 0.75, reduce_dims="time", preserve_dims="station")


# LOOKS WRONG: `preserve_dims="all"` is said to give "the quantile score at each point", I would expect "the quantile interval score", because that is what this function computes and the quantile score is a different quantity.
# LOOKS WRONG: the Returns section says the Dataset has the dimensions specified in `dims`, I would expect a reference to `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.

# NOT SETTLED: how a NaN observation with valid forecasts is treated, since the width needs no observation but the penalties do; should that point be dropped from every component and the total, or still count towards the mean interval width?
