import numpy as np
import pytest
import xarray as xr

from scores.continuous.interval_impl import interval_score

NAMES = [
    "interval_width_penalty",
    "overprediction_penalty",
    "underprediction_penalty",
    "total",
]


def _line(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"], coords={"x": np.arange(len(values))})


def _grid(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["time", "location"],
        coords={"time": [1, 2], "location": ["A", "B", "C"]},
    )


def _example():
    lower = _grid([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]])
    upper = _grid([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]])
    obs = _grid([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]])
    return lower, upper, obs


def _check(result, width, over, under, total):
    for name, expected in zip(NAMES, [width, over, under, total]):
        np.testing.assert_allclose(result[name].values, expected, rtol=1e-10, atol=1e-10)


def test_returns_dataset_with_documented_variables():
    result = interval_score(_line([1]), _line([3]), _line([2]), 0.8)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)


def test_observation_inside_interval():
    result = interval_score(_line([2]), _line([7]), _line([4]), 0.8)
    # width = 7 - 2 = 5; y is inside, so both penalties are 0; total = 5
    _check(result, 5.0, 0.0, 0.0, 5.0)


def test_observation_below_lower_quantile():
    result = interval_score(_line([10]), _line([14]), _line([7]), 0.8)
    # alpha = 0.2, 2/alpha = 10; width = 4; over = 10 * (10 - 7) = 30; total = 34
    _check(result, 4.0, 30.0, 0.0, 34.0)


def test_observation_above_upper_quantile():
    result = interval_score(_line([10]), _line([14]), _line([16]), 0.9)
    # alpha = 0.1, 2/alpha = 20; width = 4; under = 20 * (16 - 14) = 40; total = 44
    _check(result, 4.0, 0.0, 40.0, 44.0)


@pytest.mark.parametrize("obs", [2.0, 6.0])
def test_observation_on_an_endpoint_has_no_penalty(obs):
    result = interval_score(_line([2]), _line([6]), _line([obs]), 0.5)
    # width = 6 - 2 = 4; the distance to the touched endpoint is 0
    _check(result, 4.0, 0.0, 0.0, 4.0)


def test_equal_lower_and_upper_quantiles():
    result = interval_score(_line([5]), _line([5]), _line([8]), 0.5)
    # alpha = 0.5, 2/alpha = 4; width = 0; under = 4 * (8 - 5) = 12
    _check(result, 0.0, 0.0, 12.0, 12.0)


def test_negative_values():
    result = interval_score(_line([-5]), _line([-1]), _line([-8]), 0.6)
    # alpha = 0.4, 2/alpha = 5; width = 4; over = 5 * (-5 - -8) = 15; total = 19
    _check(result, 4.0, 15.0, 0.0, 19.0)


def test_default_reduces_all_dimensions_documented_example():
    result = interval_score(*_example(), 0.5)
    assert all(result[name].dims == () for name in NAMES)
    # width = (0.2 + 5 + 0 + 0.4 + 7 + 19) / 6 = 31.6 / 6
    # over = 4 * (6.5 - 4.5) / 6 = 8 / 6
    # under = 4 * ((0.4 - 0.3) + (0.1 - 0)) / 6 = 0.8 / 6
    # total = (31.6 + 8 + 0.8) / 6 = 40.4 / 6
    _check(result, 31.6 / 6, 8 / 6, 0.8 / 6, 40.4 / 6)


def test_reduce_dims_all():
    result = interval_score(*_example(), 0.5, reduce_dims="all")
    # same sums as the default: 31.6/6, 8/6, 0.8/6, 40.4/6
    _check(result, 31.6 / 6, 8 / 6, 0.8 / 6, 40.4 / 6)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "location"}])
def test_reduce_time_keep_location(kwargs):
    result = interval_score(*_example(), 0.5, **kwargs)
    assert all(result[name].dims == ("location",) for name in NAMES)
    # A: width (0.2 + 0.4)/2 = 0.3; over 0; under (0.4 + 0)/2 = 0.2; total 0.5
    # B: width (5 + 7)/2 = 6; over 0; under 0; total 6
    # C: width (0 + 19)/2 = 9.5; over (0 + 8)/2 = 4; under (0.4 + 0)/2 = 0.2; total 13.7
    _check(result, [0.3, 6, 9.5], [0, 0, 4], [0.2, 0, 0.2], [0.5, 6, 13.7])


def test_preserve_all_gives_pointwise_scores():
    result = interval_score(*_example(), 0.5, preserve_dims="all")
    result = result.transpose("time", "location")
    # width = upper - lower at each point
    # over = 4 * (6.5 - 4.5) = 8 at (2, C)
    # under = 4 * 0.1 = 0.4 at (1, A) and (1, C)
    # total = width + over + under
    _check(
        result,
        [[0.2, 5, 0], [0.4, 7, 19]],
        [[0, 0, 0], [0, 0, 8]],
        [[0.4, 0, 0.4], [0, 0, 0]],
        [[0.6, 5, 0.4], [0.4, 7, 27]],
    )


def test_weights_give_weighted_mean():
    result = interval_score(
        _line([0, 10]), _line([2, 14]), _line([3, 9]), 0.5, weights=_line([3, 1])
    )
    # point 0: width 2, over 0, under 4 * 1 = 4, total 6
    # point 1: width 4, over 4 * 1 = 4, under 0, total 8
    # width (3*2 + 4)/4 = 2.5; over (0 + 4)/4 = 1; under (3*4 + 0)/4 = 3; total (18 + 8)/4 = 6.5
    _check(result, 2.5, 1.0, 3.0, 6.5)


def test_reduce_and_preserve_together_raises():
    with pytest.raises(ValueError):
        interval_score(*_example(), 0.5, reduce_dims="time", preserve_dims="location")


@pytest.mark.parametrize("interval_range", [-0.1, 0.0, 1.0, 1.1])
def test_interval_range_outside_open_unit_interval_raises(interval_range):
    with pytest.raises(ValueError):
        interval_score(_line([1]), _line([3]), _line([2]), interval_range)


def test_lower_above_upper_anywhere_raises():
    with pytest.raises(ValueError):
        interval_score(_line([1, 5]), _line([3, 4]), _line([2, 2]), 0.5)


# LOOKS WRONG: the under-prediction indicator is written 1(y < q_u), but it should be 1(y > q_u), as in Gneiting and Raftery, because the penalty applies only when the observation is above the upper quantile.
# LOOKS WRONG: alpha = 1 - interval_range is called the "confidence level", but interval_range is the confidence level (0.9 for 90%) and alpha is its complement.
# LOOKS WRONG: the preserve_dims text says the pointwise result is the "quantile score", but it should say interval score, since that is what this function returns.

# NOT SETTLED: handling of NaN in forecasts or observations is not stated; should such points be dropped from all components and the total together, dropped per component, or make the mean NaN?
