import numpy as np
import pytest
import xarray as xr

from scores.continuous.interval_impl import interval_score

NAMES = (
    "interval_width_penalty",
    "overprediction_penalty",
    "underprediction_penalty",
    "total",
)


def _1d(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"], coords={"x": np.arange(len(values))})


def _2d(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["time", "location"],
        coords={"time": [1, 2], "location": ["A", "B", "C"]},
    )


def _data():
    lower = _2d([[2, 2, 2], [0, 0, 0]])
    upper = _2d([[10, 10, 10], [4, 4, 4]])
    obs = _2d([[1, 5, 12], [-2, 4, 7]])
    return lower, upper, obs


def _check(result, width, over, under, total):
    for name, expected in zip(NAMES, (width, over, under, total)):
        np.testing.assert_allclose(result[name].values, expected, rtol=1e-6, atol=1e-10)


def test_returns_dataset_with_documented_variables():
    result = interval_score(*_data(), 0.8)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)


def test_documented_example():
    lower = _2d([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]])
    upper = _2d([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]])
    obs = _2d([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]])
    result = interval_score(lower, upper, obs, 0.5)
    # alpha = 0.5, so 2/alpha = 4
    _check(
        result,
        31.6 / 6,  # (0.2 + 5 + 0 + 0.4 + 7 + 19) / 6
        8 / 6,  # 4 * (6.5 - 4.5) / 6
        0.8 / 6,  # (4 * (0.4 - 0.3) + 4 * (0.1 - 0)) / 6
        40.4 / 6,  # (31.6 + 8 + 0.8) / 6
    )


@pytest.mark.parametrize(
    "interval_range, factor",
    [
        (0.2, 2.5),  # 2 / (1 - 0.2)
        (0.5, 4.0),  # 2 / (1 - 0.5)
        (0.8, 10.0),  # 2 / (1 - 0.8)
        (0.9, 20.0),  # 2 / (1 - 0.9)
        (0.95, 40.0),  # 2 / (1 - 0.95)
    ],
)
def test_pointwise_below_inside_above(interval_range, factor):
    result = interval_score(
        _1d([2, 2, 2]), _1d([10, 10, 10]), _1d([1, 5, 12]), interval_range, preserve_dims="all"
    )
    _check(
        result,
        [8, 8, 8],  # 10 - 2
        [factor * 1, 0, 0],  # factor * (2 - 1)
        [0, 0, factor * 2],  # factor * (12 - 10)
        [8 + factor, 8, 8 + factor * 2],  # width + over + under
    )


def test_observation_on_interval_endpoints_has_no_penalty():
    result = interval_score(_1d([2, 2]), _1d([10, 10]), _1d([2, 10]), 0.8, preserve_dims="all")
    # y = q_l and y = q_u: both penalties are zero, width = 10 - 2 = 8
    _check(result, [8, 8], [0, 0], [0, 0], [8, 8])


def test_zero_width_interval():
    result = interval_score(_1d([3, 3, 3]), _1d([3, 3, 3]), _1d([1, 3, 6]), 0.8, preserve_dims="all")
    # over = 10 * (3 - 1) = 20; under = 10 * (6 - 3) = 30
    _check(result, [0, 0, 0], [20, 0, 0], [0, 0, 30], [20, 0, 30])


def test_negative_values():
    result = interval_score(_1d([-10, -10]), _1d([-4, -4]), _1d([-13, -1]), 0.5, preserve_dims="all")
    # width = -4 - (-10) = 6; over = 4 * 3 = 12; under = 4 * 3 = 12
    _check(result, [6, 6], [12, 0], [0, 12], [18, 18])


def test_default_reduces_all_dims():
    result = interval_score(*_data(), 0.8)
    assert all(result[name].dims == () for name in NAMES)
    # width = (3*8 + 3*4)/6 = 6; over = (10 + 20)/6 = 5
    # under = (20 + 30)/6 = 25/3; total = 6 + 5 + 25/3 = 58/3
    _check(result, 6, 5, 25 / 3, 58 / 3)


def test_reduce_dims_all():
    result = interval_score(*_data(), 0.8, reduce_dims="all")
    # same arithmetic as the default case
    _check(result, 6, 5, 25 / 3, 58 / 3)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "location"}, {"preserve_dims": "time"}])
def test_keep_time(kwargs):
    result = interval_score(*_data(), 0.8, **kwargs)
    assert all(result[name].dims == ("time",) for name in NAMES)
    _check(
        result,
        [8, 4],  # 10 - 2; 4 - 0
        [10 / 3, 20 / 3],  # 10/3; 20/3
        [20 / 3, 10],  # 20/3; 30/3
        [18, 62 / 3],  # (18 + 8 + 28)/3; (24 + 4 + 34)/3
    )


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "location"}])
def test_keep_location(kwargs):
    result = interval_score(*_data(), 0.8, **kwargs)
    assert all(result[name].dims == ("location",) for name in NAMES)
    _check(
        result,
        [6, 6, 6],  # (8 + 4)/2
        [15, 0, 0],  # (10 + 20)/2
        [0, 0, 25],  # (20 + 30)/2
        [21, 6, 31],  # width + over + under
    )


def test_weights():
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [1, 2]})
    result = interval_score(*_data(), 0.8, weights=weights)
    _check(
        result,
        5,  # (8 + 3*4)/4
        35 / 6,  # (10/3 + 3*20/3)/4
        55 / 6,  # (20/3 + 3*10)/4
        20,  # (18 + 3*62/3)/4
    )


def test_observation_broadcasts_against_forecasts():
    lower, upper, _ = _data()
    obs = xr.DataArray([1.0, 5.0, 12.0], dims=["location"], coords={"location": ["A", "B", "C"]})
    result = interval_score(lower, upper, obs, 0.8, preserve_dims="all").transpose("time", "location")
    _check(
        result,
        [[8, 8, 8], [4, 4, 4]],  # q_u - q_l
        [[10, 0, 0], [0, 0, 0]],  # 10 * (2 - 1)
        [[0, 0, 20], [0, 10, 80]],  # 10*(12-10); 10*(5-4), 10*(12-4)
        [[18, 8, 28], [4, 14, 84]],  # width + over + under
    )


@pytest.mark.parametrize("interval_range", [-0.1, 0.0, 1.0, 1.1])
def test_invalid_interval_range_raises(interval_range):
    with pytest.raises(ValueError):
        interval_score(*_data(), interval_range)


def test_any_crossed_interval_raises():
    with pytest.raises(ValueError):
        interval_score(_1d([1, 5]), _1d([2, 4]), _1d([1, 1]), 0.8)


# LOOKS WRONG: the under-prediction indicator is 1(y < q_u), I would expect 1(y > q_u), because Gneiting and Raftery (Section 6.2) and the documented example penalise observations above the upper quantile.
# LOOKS WRONG: alpha is called the "confidence level" equal to 1 - interval_range, I would expect "significance level", because interval_range is itself described as the confidence level.
# LOOKS WRONG: preserve_dims="all" is said to give "the quantile score at each point", I would expect the interval score and its components, because that is what this function returns.
# NOT SETTLED: when an observation is missing (NaN) but both forecasts are present, should that point's width penalty still count in the mean, or should the point be dropped from all four components?
