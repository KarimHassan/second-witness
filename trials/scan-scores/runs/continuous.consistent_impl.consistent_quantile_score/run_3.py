import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_quantile_score


def identity(x):
    return x


def cube(x):
    return x**3


def square(x):
    return x**2


def da(values, dims=("time",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def grid():
    fcst = da([[1, 4], [3, 2]], ("station", "time"))
    obs = da([[3, 1], [3, 6]], ("station", "time"))
    return fcst, obs


# For grid(), g(t) = t, alpha = 0.2:
# (0,0): x=1 <= y=3 -> 0.2 * (3 - 1) = 0.4
# (0,1): y=1 <  x=4 -> 0.8 * (4 - 1) = 2.4
# (1,0): x=3 <= y=3 -> 0.2 * (3 - 3) = 0.0
# (1,1): x=2 <= y=6 -> 0.2 * (6 - 2) = 0.8


def test_documented_example_pointwise():
    result = consistent_quantile_score(
        da([1, 2, 3]), da([1.5, 2.5, 2]), alpha=0.5, g=square, preserve_dims="all"
    )
    # 0.5*(2.25-1)=0.625; 0.5*(6.25-4)=1.125; 0.5*(9-4)=2.5
    np.testing.assert_allclose(result.values, [0.625, 1.125, 2.5])


def test_documented_example_mean():
    result = consistent_quantile_score(da([1, 2, 3]), da([1.5, 2.5, 2]), alpha=0.5, g=square)
    # (0.625 + 1.125 + 2.5) / 3 = 4.25 / 3
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 4.25 / 3)


@pytest.mark.parametrize(
    "alpha, expected",
    [
        # under: 0.1*(5-2)=0.3; over: 0.9*(5-2)=2.7
        (0.1, [0.3, 2.7]),
        # under: 0.9*(5-2)=2.7; over: 0.1*(5-2)=0.3
        (0.9, [2.7, 0.3]),
    ],
)
def test_alpha_weights_under_and_over_forecasts(alpha, expected):
    result = consistent_quantile_score(da([2, 5]), da([5, 2]), alpha=alpha, g=identity, preserve_dims="all")
    np.testing.assert_allclose(result.values, expected)


def test_nonlinear_g_with_negative_values():
    result = consistent_quantile_score(da([-2, 1, -1]), da([1, -2, -3]), alpha=0.3, g=cube, preserve_dims="all")
    # x<=y: 0.3*(1-(-8)) = 2.7
    # y<x: 0.7*(1-(-8)) = 6.3
    # y<x: 0.7*(-1-(-27)) = 18.2
    np.testing.assert_allclose(result.values, [2.7, 6.3, 18.2])


def test_exponential_g():
    result = consistent_quantile_score(da([0, 1]), da([1, 0]), alpha=0.25, g=np.exp, preserve_dims="all")
    # 0.25*(e-1); 0.75*(e-1)
    np.testing.assert_allclose(result.values, [0.25 * (np.e - 1), 0.75 * (np.e - 1)])


def test_perfect_forecast_scores_zero():
    values = da([-3, 0, 2.5, 100])
    result = consistent_quantile_score(values, values, alpha=0.7, g=cube, preserve_dims="all")
    # g(x) - g(x) = 0 at every point
    np.testing.assert_allclose(result.values, [0, 0, 0, 0])


def test_constant_g_scores_zero():
    result = consistent_quantile_score(da([1, 5]), da([4, 2]), alpha=0.4, g=lambda x: x * 0 + 7)
    # g(x) - g(y) = 7 - 7 = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_default_reduces_all_dims():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity)
    # (0.4 + 2.4 + 0 + 0.8) / 4 = 0.9
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.9)


def test_reduce_dims_all():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, reduce_dims="all")
    # (0.4 + 2.4 + 0 + 0.8) / 4 = 0.9
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.9)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_keep_station_dimension(kwargs):
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, **kwargs)
    # station 0: (0.4+2.4)/2=1.4; station 1: (0+0.8)/2=0.4
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.values, [1.4, 0.4])


def test_weighted_mean():
    result = consistent_quantile_score(
        da([1, 4, 2]), da([3, 1, 6]), alpha=0.2, g=identity, weights=da([1, 2, 5])
    )
    # scores 0.4, 2.4, 0.8; (1*0.4 + 2*2.4 + 5*0.8) / (1+2+5) = 9.2/8 = 1.15
    np.testing.assert_allclose(result.values, 1.15)


def test_zero_weight_excludes_point():
    result = consistent_quantile_score(
        da([1, 4, 2]), da([3, 1, 6]), alpha=0.2, g=identity, weights=da([1, 0, 1])
    )
    # (0.4 + 0.8) / 2 = 0.6
    np.testing.assert_allclose(result.values, 0.6)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_unit_interval_raises(alpha):
    with pytest.raises(ValueError):
        consistent_quantile_score(da([1, 2]), da([2, 1]), alpha=alpha, g=identity)


# LOOKS WRONG: the example uses g(x) = x**2 as the "nondecreasing function", I would expect a function nondecreasing on all reals such as g(x) = x or x**3, because x**2 decreases for x < 0 and can give negative scores (x=-2, y=-1, alpha=0.5 gives -1.5), contradicting 0 <= S.
# LOOKS WRONG: Returns says the dimensions are "specified by `dims`" and refers to "`dims` is None", I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.

# NOT SETTLED: a NaN in some forecast or observation values could be skipped in the mean or make the mean NaN; which should the function do?
