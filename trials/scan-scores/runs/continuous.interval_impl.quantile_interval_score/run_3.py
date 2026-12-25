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
        np.array(data, dtype=float),
        dims=["time", "location"],
        coords={"time": [1, 2], "location": ["A", "B"]},
    )


def _inputs():
    lower = _grid([[2, 2], [2, 2]])
    upper = _grid([[5, 5], [5, 5]])
    obs = _grid([[0, 3], [7, 6]])
    return lower, upper, obs


def _check(result, width, over, under, total):
    for name, expected in zip(NAMES, [width, over, under, total]):
        np.testing.assert_allclose(result[name].values, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "y, over, under, total",
    [
        # below: over = (2 - 0) / 0.1 = 20; total = 3 + 20 = 23
        (0.0, 20.0, 0.0, 23.0),
        # inside: total = width = 5 - 2 = 3
        (3.0, 0.0, 0.0, 3.0),
        # above: under = (7 - 5) / (1 - 0.9) = 20; total = 3 + 20 = 23
        (7.0, 0.0, 20.0, 23.0),
        # on lower bound: indicator y < q_l is false; total = 3
        (2.0, 0.0, 0.0, 3.0),
        # on upper bound: indicator y > q_u is false; total = 3
        (5.0, 0.0, 0.0, 3.0),
    ],
)
def test_single_point(y, over, under, total):
    result = quantile_interval_score(xr.DataArray([2.0]), xr.DataArray([5.0]), xr.DataArray([y]), 0.1, 0.9)
    _check(result, 3.0, over, under, total)


@pytest.mark.parametrize(
    "y, over, under, total",
    [
        # over = (2 - 1) / 0.2 = 5; total = 3 + 5 = 8
        (1.0, 5.0, 0.0, 8.0),
        # under = (6 - 5) / (1 - 0.7) = 10/3; total = 3 + 10/3 = 19/3
        (6.0, 0.0, 10.0 / 3.0, 19.0 / 3.0),
    ],
)
def test_asymmetric_levels(y, over, under, total):
    result = quantile_interval_score(xr.DataArray([2.0]), xr.DataArray([5.0]), xr.DataArray([y]), 0.2, 0.7)
    _check(result, 3.0, over, under, total)


def test_negative_values():
    # width = -1 - (-4) = 3; over = (-4 - (-6)) / 0.25 = 8; total = 11
    result = quantile_interval_score(
        xr.DataArray([-4.0]), xr.DataArray([-1.0]), xr.DataArray([-6.0]), 0.25, 0.75
    )
    _check(result, 3.0, 8.0, 0.0, 11.0)


def test_equal_quantiles_allowed():
    # width = 0; under = (6 - 4) / (1 - 0.75) = 8; total = 8
    result = quantile_interval_score(
        xr.DataArray([4.0]), xr.DataArray([4.0]), xr.DataArray([6.0]), 0.25, 0.75
    )
    _check(result, 0.0, 0.0, 8.0, 8.0)


def test_returns_dataset_with_documented_variables():
    result = quantile_interval_score(*_inputs(), 0.1, 0.9)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == set(NAMES)


def test_default_reduces_all_dims():
    result = quantile_interval_score(*_inputs(), 0.1, 0.9)
    assert result["total"].dims == ()
    # over = 20/4 = 5; under = (20 + 10)/4 = 7.5; total = 3 + 5 + 7.5 = 15.5
    _check(result, 3.0, 5.0, 7.5, 15.5)


def test_reduce_dims_all():
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, reduce_dims="all")
    assert result["total"].dims == ()
    # same arithmetic as the default: 3 + 5 + 7.5 = 15.5
    _check(result, 3.0, 5.0, 7.5, 15.5)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["time"]}, {"reduce_dims": ["location"]}])
def test_keep_time(kwargs):
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, **kwargs)
    assert result["total"].dims == ("time",)
    # time 1: over = (20 + 0)/2 = 10; total = 13
    # time 2: under = (20 + 10)/2 = 15; total = 18
    _check(result, [3, 3], [10, 0], [0, 15], [13, 18])


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["location"]}, {"reduce_dims": ["time"]}])
def test_keep_location(kwargs):
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, **kwargs)
    assert result["total"].dims == ("location",)
    # A: over = (20 + 0)/2 = 10; under = (0 + 20)/2 = 10; total = 23
    # B: under = (0 + 10)/2 = 5; total = 8
    _check(result, [3, 3], [10, 0], [10, 5], [23, 8])


def test_preserve_all():
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, preserve_dims="all")
    result = result.transpose("time", "location")
    # y=0: 3+20=23; y=3: 3; y=7: 3+20=23; y=6: 3+10=13
    _check(
        result,
        [[3, 3], [3, 3]],
        [[20, 0], [0, 0]],
        [[0, 0], [20, 10]],
        [[23, 3], [23, 13]],
    )


def test_weights_reduce_all():
    weights = xr.DataArray([1.0, 3.0], dims=["location"], coords={"location": ["A", "B"]})
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, weights=weights)
    # total weight = 1+3+1+3 = 8; over = 20/8 = 2.5
    # under = (20*1 + 10*3)/8 = 6.25; total = 3 + 2.5 + 6.25 = 11.75
    _check(result, 3.0, 2.5, 6.25, 11.75)


def test_weights_preserve_time():
    weights = xr.DataArray([1.0, 3.0], dims=["location"], coords={"location": ["A", "B"]})
    result = quantile_interval_score(*_inputs(), 0.1, 0.9, weights=weights, preserve_dims=["time"])
    # time 1: over = 20*1/4 = 5; total = 8
    # time 2: under = (20*1 + 10*3)/4 = 12.5; total = 15.5
    _check(result, [3, 3], [5, 0], [0, 12.5], [8, 15.5])


def test_broadcast_scalar_quantiles():
    obs = xr.DataArray([0.0, 3.0, 7.0], dims=["time"])
    result = quantile_interval_score(xr.DataArray(2.0), xr.DataArray(5.0), obs, 0.1, 0.9)
    # over = 20/3; under = 20/3; total = 3 + 40/3 = 49/3
    _check(result, 3.0, 20.0 / 3.0, 20.0 / 3.0, 49.0 / 3.0)


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    dims = ["time", "location"]
    lower = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], coords=coords, dims=dims)
    upper = xr.DataArray([[0.3, 15.0, 0.0], [0.8, 14.1, 25.5]], coords=coords, dims=dims)
    obs = xr.DataArray([[0.4, 13.4, 0.1], [0.4, 10.2, 4.5]], coords=coords, dims=dims)
    result = quantile_interval_score(lower, upper, obs, 0.1, 0.6)
    # width = (0.2+5+0+0.4+7+19)/6 = 31.6/6
    # over = (6.5-4.5)/0.1/6 = 20/6
    # under = (0.1+0.1)/0.4/6 = 0.5/6
    # total = (31.6+20+0.5)/6 = 52.1/6
    _check(result, 31.6 / 6, 20.0 / 6, 0.5 / 6, 52.1 / 6)


@pytest.mark.parametrize(
    "low, high",
    [(0.0, 0.9), (0.1, 1.0), (-0.1, 0.9), (0.1, 1.1), (0.9, 0.1), (0.5, 0.5)],
)
def test_invalid_levels_raise(low, high):
    with pytest.raises(ValueError):
        quantile_interval_score(*_inputs(), low, high)


def test_crossed_quantiles_raise():
    lower = _grid([[2, 6], [2, 2]])
    upper = _grid([[5, 5], [5, 5]])
    obs = _grid([[0, 3], [7, 6]])
    with pytest.raises(ValueError):
        quantile_interval_score(lower, upper, obs, 0.1, 0.9)


def test_both_reduce_and_preserve_raise():
    with pytest.raises(Exception):
        quantile_interval_score(*_inputs(), 0.1, 0.9, reduce_dims=["time"], preserve_dims=["location"])


def test_negative_weights_raise():
    weights = xr.DataArray([1.0, -1.0], dims=["location"], coords={"location": ["A", "B"]})
    with pytest.raises(Exception):
        quantile_interval_score(*_inputs(), 0.1, 0.9, weights=weights)


# LOOKS WRONG: preserve_dims="all" is said to give "the quantile score at each point", I would expect "the quantile interval score", because the quantile score is a different, single-quantile measure.
# LOOKS WRONG: Returns says the Dataset has the dimensions specified in "dims", I would expect a reference to reduce_dims/preserve_dims, because the signature has no dims argument.

# NOT SETTLED: A missing obs leaves the width computable but the other penalties unknown; should every component and total be averaged over the same complete cases, or may the width include that point?
