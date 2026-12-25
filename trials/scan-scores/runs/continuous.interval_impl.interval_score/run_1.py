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


def _grid(data):
    return xr.DataArray(
        data,
        dims=["time", "location"],
        coords={"time": [1, 2], "location": ["A", "B", "C"]},
    )


def _example():
    lower = _grid([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]])
    upper = _grid([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]])
    obs = _grid([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]])
    return lower, upper, obs


def _line(data):
    return xr.DataArray(data, dims=["x"], coords={"x": np.arange(len(data))})


def _check(result, width, over, under, total, dims=()):
    for name, expected in zip(NAMES, [width, over, under, total]):
        actual = result[name]
        assert set(actual.dims) == set(dims), name
        if dims:
            actual = actual.transpose(*dims)
        np.testing.assert_allclose(actual.values, expected, rtol=1e-10, atol=1e-12, err_msg=name)


def test_returns_dataset_with_documented_variables():
    result = interval_score(*_example(), 0.5)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)


def test_documented_example_default_reduces_all_dims():
    # alpha = 0.5, so 2/alpha = 4
    result = interval_score(*_example(), 0.5)
    _check(
        result,
        31.6 / 6,  # (0.2 + 5 + 0 + 0.4 + 7 + 19) / 6
        8 / 6,  # 4 * (6.5 - 4.5) / 6
        0.8 / 6,  # (4 * (0.4 - 0.3) + 4 * (0.1 - 0)) / 6
        40.4 / 6,  # (31.6 + 8 + 0.8) / 6
    )


def test_preserve_all_gives_pointwise_scores():
    result = interval_score(*_example(), 0.5, preserve_dims="all")
    _check(
        result,
        [[0.2, 5, 0], [0.4, 7, 19]],  # upper - lower
        [[0, 0, 0], [0, 0, 8]],  # 4 * (6.5 - 4.5) = 8
        [[0.4, 0, 0.4], [0, 0, 0]],  # 4 * 0.1 = 0.4
        [[0.6, 5, 0.4], [0.4, 7, 27]],  # sum of the three penalties
        dims=("time", "location"),
    )


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "location"}])
def test_mean_over_time(kwargs):
    result = interval_score(*_example(), 0.5, **kwargs)
    _check(
        result,
        [0.3, 6, 9.5],  # (0.2+0.4)/2, (5+7)/2, (0+19)/2
        [0, 0, 4],  # (0+8)/2
        [0.2, 0, 0.2],  # (0.4+0)/2
        [0.5, 6, 13.7],  # (0.6+0.4)/2, (5+7)/2, (0.4+27)/2
        dims=("location",),
    )


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "location"}, {"preserve_dims": "time"}])
def test_mean_over_location(kwargs):
    result = interval_score(*_example(), 0.5, **kwargs)
    _check(
        result,
        [5.2 / 3, 26.4 / 3],  # (0.2+5+0)/3, (0.4+7+19)/3
        [0, 8 / 3],  # (0+0+8)/3
        [0.8 / 3, 0],  # (0.4+0+0.4)/3
        [6 / 3, 34.4 / 3],  # (0.6+5+0.4)/3, (0.4+7+27)/3
        dims=("time",),
    )


def test_reduce_dims_all():
    result = interval_score(*_example(), 0.5, reduce_dims="all")
    _check(result, 31.6 / 6, 8 / 6, 0.8 / 6, 40.4 / 6)


def test_ninety_percent_interval_below_inside_above():
    lower = _line([2.0, 2.0, 2.0])
    upper = _line([8.0, 8.0, 8.0])
    obs = _line([0.0, 5.0, 11.0])
    result = interval_score(lower, upper, obs, 0.9, preserve_dims="all")
    # alpha = 0.1, so 2/alpha = 20
    _check(
        result,
        [6, 6, 6],  # 8 - 2
        [40, 0, 0],  # 20 * (2 - 0)
        [0, 0, 60],  # 20 * (11 - 8)
        [46, 6, 66],  # 6+40, 6, 6+60
        dims=("x",),
    )


@pytest.mark.parametrize(
    "interval_range, factor",
    [
        (0.2, 2.5),  # 2 / 0.8
        (0.5, 4.0),  # 2 / 0.5
        (0.8, 10.0),  # 2 / 0.2
        (0.95, 40.0),  # 2 / 0.05
    ],
)
def test_penalty_factor_depends_on_interval_range(interval_range, factor):
    lower = _line([-5.0, -5.0])
    upper = _line([-1.0, -1.0])
    obs = _line([-7.0, 2.0])
    result = interval_score(lower, upper, obs, interval_range, preserve_dims="all")
    _check(
        result,
        [4, 4],  # -1 - (-5)
        [2 * factor, 0],  # factor * (-5 - (-7))
        [0, 3 * factor],  # factor * (2 - (-1))
        [4 + 2 * factor, 4 + 3 * factor],
        dims=("x",),
    )


def test_observation_on_interval_endpoints_has_no_penalty():
    lower = _line([1.0, 1.0])
    upper = _line([4.0, 4.0])
    obs = _line([1.0, 4.0])
    result = interval_score(lower, upper, obs, 0.8, preserve_dims="all")
    # y - q is zero at each endpoint, so only the width 4 - 1 = 3 remains
    _check(result, [3, 3], [0, 0], [0, 0], [3, 3], dims=("x",))


def test_equal_lower_and_upper_quantiles():
    fcst = _line([3.0, 3.0])
    obs = _line([1.0, 6.0])
    result = interval_score(fcst, fcst, obs, 0.5, preserve_dims="all")
    # width 0; over 4 * (3 - 1) = 8; under 4 * (6 - 3) = 12
    _check(result, [0, 0], [8, 0], [0, 12], [8, 12], dims=("x",))


def test_weights_give_weighted_mean():
    weights = xr.DataArray([1.0, 2.0, 3.0], dims=["location"], coords={"location": ["A", "B", "C"]})
    result = interval_score(*_example(), 0.5, weights=weights)
    # total weight over 2 times and 3 locations = 2 * (1 + 2 + 3) = 12
    _check(
        result,
        81.6 / 12,  # 1*(0.2+0.4) + 2*(5+7) + 3*(0+19)
        24 / 12,  # 3 * 8
        1.6 / 12,  # 1*0.4 + 3*0.4
        107.2 / 12,  # 81.6 + 24 + 1.6
    )


def test_inputs_are_not_modified():
    lower, upper, obs = _example()
    originals = [lower.copy(deep=True), upper.copy(deep=True), obs.copy(deep=True)]
    interval_score(lower, upper, obs, 0.5)
    for actual, original in zip([lower, upper, obs], originals):
        xr.testing.assert_identical(actual, original)


@pytest.mark.parametrize("interval_range", [0.0, 1.0, -0.1, 1.5])
def test_interval_range_outside_open_unit_interval_raises(interval_range):
    with pytest.raises(ValueError):
        interval_score(*_example(), interval_range)


def test_any_crossed_quantiles_raise():
    lower = _line([1.0, 5.0])
    upper = _line([2.0, 4.0])
    obs = _line([1.5, 4.5])
    with pytest.raises(ValueError):
        interval_score(lower, upper, obs, 0.5)


# LOOKS WRONG: the under-prediction penalty uses 1(y < q_u), I would expect 1(y > q_u), because Gneiting & Raftery penalise observations above the upper quantile and (y - q_u) would otherwise give a negative penalty.
# LOOKS WRONG: alpha is called the "confidence level" equal to 1 - interval_range, I would expect "significance (non-coverage) level", because interval_range is itself described as the confidence level.
# LOOKS WRONG: preserve_dims="all" is said to give "the quantile score at each point", I would expect the interval score and its penalty components, because that is what this function returns.
# NOT SETTLED: handling of NaN in obs or forecasts is not stated; should NaN points be skipped or propagated, and should the width penalty still count a point whose observation is missing?
