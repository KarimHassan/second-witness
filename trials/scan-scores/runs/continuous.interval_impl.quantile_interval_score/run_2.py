import numpy as np
import pytest
import xarray as xr

from scores.continuous.interval_impl import quantile_interval_score

NAMES = [
    "interval_width_penalty",
    "overprediction_penalty",
    "underprediction_penalty",
    "total",
]


def _grid(data):
    return xr.DataArray(
        data=data,
        coords={"time": [1, 2], "location": ["A", "B", "C"]},
        dims=["time", "location"],
    )


def _example():
    lower = _grid([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]])
    upper = _grid([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]])
    obs = _grid([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]])
    return lower, upper, obs


def _line(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"])


def _check(result, width, over, under, total, dims=()):
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)
    for name, expected in zip(NAMES, [width, over, under, total]):
        actual = result[name]
        assert set(actual.dims) == set(dims)
        if dims:
            actual = actual.transpose(*dims)
        np.testing.assert_allclose(actual.values, expected, rtol=1e-10, atol=1e-12)


def test_documented_example_reduces_all_dims_by_default():
    lower, upper, obs = _example()
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6)
    _check(
        result,
        31.6 / 6,  # widths: 0.2+5+0+0.4+7+19 = 31.6
        20 / 6,  # only y=4.5<6.5: (6.5-4.5)/0.1 = 20
        0.5 / 6,  # (0.4-0.3)/0.4 + (0.1-0)/0.4 = 0.5
        52.1 / 6,  # 31.6+20+0.5 = 52.1
    )


def test_preserve_all_gives_pointwise_scores():
    lower, upper, obs = _example()
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6, preserve_dims="all")
    _check(
        result,
        [[0.2, 5.0, 0.0], [0.4, 7.0, 19.0]],  # upper-lower
        [[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]],  # (6.5-4.5)/0.1 = 20
        [[0.25, 0.0, 0.25], [0.0, 0.0, 0.0]],  # 0.1/(1-0.6) = 0.25
        [[0.45, 5.0, 0.25], [0.4, 7.0, 39.0]],  # sum of the three
        dims=("time", "location"),
    )


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["location"]}, {"reduce_dims": ["time"]}])
def test_reduce_over_time(kwargs):
    lower, upper, obs = _example()
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6, **kwargs)
    _check(
        result,
        [0.3, 6.0, 9.5],  # (0.2+0.4)/2, (5+7)/2, (0+19)/2
        [0.0, 0.0, 10.0],  # (0+20)/2
        [0.125, 0.0, 0.125],  # (0.25+0)/2
        [0.425, 6.0, 19.625],  # sum of the three
        dims=("location",),
    )


def test_reduce_over_location():
    lower, upper, obs = _example()
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6, reduce_dims="location")
    _check(
        result,
        [5.2 / 3, 26.4 / 3],  # 0.2+5+0, 0.4+7+19
        [0.0, 20 / 3],  # 0, 20
        [0.5 / 3, 0.0],  # 0.25+0.25, 0
        [5.7 / 3, 46.4 / 3],  # 0.45+5+0.25, 0.4+7+39
        dims=("time",),
    )


def test_reduce_dims_all():
    lower, upper, obs = _example()
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6, reduce_dims="all")
    _check(result, 31.6 / 6, 20 / 6, 0.5 / 6, 52.1 / 6)  # same as default


def test_weighted_mean():
    lower, upper, obs = _example()
    weights = xr.DataArray([1.0, 2.0, 3.0], coords={"location": ["A", "B", "C"]}, dims=["location"])
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6, weights=weights)
    _check(
        result,
        81.6 / 12,  # 1*0.6 + 2*12 + 3*19 = 81.6; weight sum = 2*(1+2+3) = 12
        60 / 12,  # 3*20
        1.0 / 12,  # 1*0.25 + 3*0.25
        142.6 / 12,  # 81.6+60+1
    )


def test_central_80_percent_interval_matches_winkler_score():
    lower = _line([2, 2, 2])
    upper = _line([6, 6, 6])
    obs = _line([1, 4, 9])
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.9, preserve_dims="all")
    _check(
        result,
        [4, 4, 4],  # 6-2
        [10, 0, 0],  # (2/0.2)*(2-1)
        [0, 0, 30],  # (2/0.2)*(9-6)
        [14, 4, 34],
        dims=("x",),
    )


def test_asymmetric_levels_use_separate_penalty_factors():
    lower = _line([2, 2])
    upper = _line([6, 6])
    obs = _line([1, 9])
    result = quantile_interval_score(lower, upper, obs, 0.25, 0.9, preserve_dims="all")
    _check(
        result,
        [4, 4],  # 6-2
        [4, 0],  # (2-1)/0.25
        [0, 30],  # (9-6)/(1-0.9)
        [8, 34],
        dims=("x",),
    )


def test_observation_on_interval_endpoints_has_no_penalty():
    result = quantile_interval_score(
        _line([2, 2]), _line([6, 6]), _line([2, 6]), 0.1, 0.9, preserve_dims="all"
    )
    _check(result, [4, 4], [0, 0], [0, 0], [4, 4], dims=("x",))  # strict inequalities


def test_zero_width_interval_is_allowed():
    result = quantile_interval_score(
        _line([3, 3]), _line([3, 3]), _line([1, 5]), 0.1, 0.9, preserve_dims="all"
    )
    # (3-1)/0.1 = 20; (5-3)/(1-0.9) = 20
    _check(result, [0, 0], [20, 0], [0, 20], [20, 20], dims=("x",))


def test_negative_values():
    result = quantile_interval_score(_line([-5]), _line([-2]), _line([-7]), 0.2, 0.7)
    _check(result, 3, 10, 0, 13)  # -2-(-5) = 3; (-5-(-7))/0.2 = 10


def test_total_equals_rescaled_pinball_losses():
    lower = np.array([-1.0, 0.0, 2.0, 3.0])
    upper = np.array([1.0, 4.0, 2.5, 8.0])
    obs = np.array([-3.0, 1.0, 5.0, 8.0])
    low_level, up_level = 0.15, 0.8
    # pinball: (1[y<q] - a) * (q - y)
    pin_low = ((obs < lower) - low_level) * (lower - obs)
    pin_up = ((obs < upper) - up_level) * (upper - obs)
    # pin_low/a_l + pin_up/(1-a_u) is algebraically equal to the documented equation
    expected = pin_low / low_level + pin_up / (1 - up_level)
    result = quantile_interval_score(
        _line(lower), _line(upper), _line(obs), low_level, up_level, preserve_dims="all"
    )
    np.testing.assert_allclose(result["total"].values, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "low_level, up_level",
    [(0.0, 0.9), (0.1, 1.0), (-0.1, 0.9), (0.1, 1.1), (0.9, 0.1), (0.5, 0.5)],
)
def test_invalid_quantile_levels_raise(low_level, up_level):
    with pytest.raises(ValueError):
        quantile_interval_score(_line([1]), _line([2]), _line([1.5]), low_level, up_level)


def test_any_crossed_quantiles_raise():
    with pytest.raises(ValueError):
        quantile_interval_score(_line([1, 3]), _line([2, 2]), _line([1.5, 2.5]), 0.1, 0.9)


# LOOKS WRONG: "the errors will be the quantile score at each point", I would expect "quantile interval score", because this function returns interval score components rather than a single quantile score.
# LOOKS WRONG: "A Dataset with the dimensions specified in ``dims``", I would expect a reference to reduce_dims/preserve_dims, because the signature has no dims argument.

# NOT SETTLED: a NaN observation with valid forecasts could drop that point from all components or only from the obs-dependent penalties; should interval_width_penalty include it, and must total still equal the sum of the reduced components?
