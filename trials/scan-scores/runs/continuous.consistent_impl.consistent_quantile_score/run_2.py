import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_quantile_score


def identity(t):
    return t


def square(t):
    return t**2


def cube(t):
    return t**3


def hinge(t):
    return np.maximum(t - 2, 0)


def da1(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["time"])


def da2(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["station", "time"],
        coords={"station": [10, 20], "time": [0, 1, 2]},
    )


def grid():
    fcst = da2([[1, 4, 2], [0, -3, 5]])
    obs = da2([[3, 1, 2], [-1, 2, 9]])
    return fcst, obs


# alpha = 0.2, g(t) = t
GRID_SCORES = [
    [0.4, 2.4, 0.0],  # 0.2*(3-1), 0.8*(4-1), 0.2*(2-2)
    [0.8, 1.0, 0.8],  # 0.8*(0-(-1)), 0.2*(2-(-3)), 0.2*(9-5)
]


def test_documented_example_pointwise():
    result = consistent_quantile_score(
        da1([1, 2, 3]), da1([1.5, 2.5, 2.0]), alpha=0.5, g=square, preserve_dims="all"
    )
    # 0.5*(2.25-1)=0.625, 0.5*(6.25-4)=1.125, 0.5*(9-4)=2.5
    np.testing.assert_allclose(result.values, [0.625, 1.125, 2.5])


def test_documented_example_mean():
    result = consistent_quantile_score(da1([1, 2, 3]), da1([1.5, 2.5, 2.0]), alpha=0.5, g=square)
    assert result.dims == ()
    # (0.625+1.125+2.5)/3 = 4.25/3
    np.testing.assert_allclose(result.values, 4.25 / 3)


def test_pointwise_identity_g_is_pinball_loss():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, preserve_dims="all")
    np.testing.assert_allclose(result.transpose("station", "time").values, GRID_SCORES)


def test_cubic_g_with_negative_values():
    result = consistent_quantile_score(
        da1([-2, 1, 2]), da1([1, -2, 2]), alpha=0.9, g=cube, preserve_dims="all"
    )
    # 0.9*(1-(-8))=8.1, 0.1*(1-(-8))=0.9, 0.9*(8-8)=0
    np.testing.assert_allclose(result.values, [8.1, 0.9, 0.0])


def test_g_with_flat_section():
    result = consistent_quantile_score(
        da1([0, 1, 5, 4]), da1([1, 5, 1, 6]), alpha=0.7, g=hinge, preserve_dims="all"
    )
    # 0.7*(0-0)=0, 0.7*(3-0)=2.1, 0.3*(3-0)=0.9, 0.7*(4-2)=1.4
    np.testing.assert_allclose(result.values, [0.0, 2.1, 0.9, 1.4])


def test_exponential_g():
    result = consistent_quantile_score(
        da1([0, 1]), da1([1, 0]), alpha=0.25, g=np.exp, preserve_dims="all"
    )
    # 0.25*(e-1), 0.75*(e-1)
    np.testing.assert_allclose(result.values, [0.25 * (np.e - 1), 0.75 * (np.e - 1)])


def test_constant_g_gives_zero():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.3, g=lambda t: t * 0 + 7)
    # every difference is 7-7 = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_perfect_forecast_scores_zero():
    data = da1([-3, 0, 4])
    result = consistent_quantile_score(data, data, alpha=0.8, g=cube, preserve_dims="all")
    # g(x)-g(x) = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0])


@pytest.mark.parametrize("alpha", [0.01, 0.5, 0.99])
def test_scores_are_non_negative(alpha):
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=alpha, g=cube, preserve_dims="all")
    assert np.all(result.values >= 0)


def test_true_quantile_minimises_mean_score():
    obs = da1([1, 2, 3, 4, 5])
    means = [
        float(consistent_quantile_score(da1([x] * 5), obs, alpha=0.7, g=cube))
        for x in [1, 2, 3, 4, 5]
    ]
    # the 0.7-quantile of {1,...,5} is 4, since P(Y<4)=0.6 and P(Y<=4)=0.8
    assert int(np.argmin(means)) == 3


def test_default_reduces_all_dims():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity)
    assert result.dims == ()
    # (0.4+2.4+0+0.8+1.0+0.8)/6 = 5.4/6
    np.testing.assert_allclose(result.values, 0.9)


def test_reduce_dims_all():
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, reduce_dims="all")
    assert result.dims == ()
    # 5.4/6
    np.testing.assert_allclose(result.values, 0.9)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": ["station"]}])
def test_mean_over_time(kwargs):
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, **kwargs)
    assert result.dims == ("station",)
    np.testing.assert_array_equal(result["station"].values, [10, 20])
    # (0.4+2.4+0)/3, (0.8+1.0+0.8)/3
    np.testing.assert_allclose(result.values, [2.8 / 3, 2.6 / 3])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": ["station"]}, {"preserve_dims": "time"}])
def test_mean_over_station(kwargs):
    fcst, obs = grid()
    result = consistent_quantile_score(fcst, obs, alpha=0.2, g=identity, **kwargs)
    assert result.dims == ("time",)
    # (0.4+0.8)/2, (2.4+1.0)/2, (0+0.8)/2
    np.testing.assert_allclose(result.values, [0.6, 1.7, 0.4])


def test_weighted_mean():
    result = consistent_quantile_score(
        da1([1, 2, 3]), da1([1.5, 2.5, 2.0]), alpha=0.5, g=square, weights=da1([1, 2, 3])
    )
    # (1*0.625 + 2*1.125 + 3*2.5)/(1+2+3) = 10.375/6
    np.testing.assert_allclose(result.values, 10.375 / 6)


def test_zero_weight_excludes_point():
    result = consistent_quantile_score(
        da1([1, 2, 3]), da1([1.5, 2.5, 2.0]), alpha=0.5, g=square, weights=da1([0, 1, 1])
    )
    # (1.125+2.5)/2
    np.testing.assert_allclose(result.values, 1.8125)


def test_broadcast_weights_over_reduced_dim():
    fcst, obs = grid()
    weights = xr.DataArray([1.0, 3.0], dims=["station"], coords={"station": [10, 20]})
    result = consistent_quantile_score(
        fcst, obs, alpha=0.2, g=identity, preserve_dims="time", weights=weights
    )
    # (0.4+3*0.8)/4, (2.4+3*1.0)/4, (0+3*0.8)/4
    np.testing.assert_allclose(result.values, [0.7, 1.35, 0.6])


def test_forecast_with_extra_dim_broadcasts_against_obs():
    fcst = xr.DataArray([[1.0, 3.0], [4.0, 0.0]], dims=["lead", "time"])
    obs = da1([2, 2])
    result = consistent_quantile_score(
        fcst, obs, alpha=0.1, g=identity, preserve_dims="lead"
    )
    # lead 0: (0.1*1 + 0.9*1)/2 = 0.5; lead 1: (0.9*2 + 0.1*2)/2 = 1.0
    np.testing.assert_allclose(result.values, [0.5, 1.0])


def test_inputs_are_not_modified():
    fcst, obs = grid()
    fcst_before, obs_before = fcst.copy(deep=True), obs.copy(deep=True)
    consistent_quantile_score(fcst, obs, alpha=0.2, g=square)
    xr.testing.assert_identical(fcst, fcst_before)
    xr.testing.assert_identical(obs, obs_before)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_interval_raises(alpha):
    with pytest.raises(ValueError):
        consistent_quantile_score(da1([1, 2]), da1([2, 1]), alpha=alpha, g=identity)


# LOOKS WRONG: the example uses g(x) = x**2 although g must be nondecreasing on the real numbers; I would expect e.g. g(x) = x or x**3, since x**2 decreases for x < 0 and can then give negative scores, contradicting 0 <= S.
# LOOKS WRONG: Returns says the dimensions are those "specified by `dims`" and refers to `dims` being None; I would expect `reduce_dims`/`preserve_dims`, since the signature has no `dims` argument.

# NOT SETTLED: a NaN in fcst or obs could be skipped in the mean or make the mean NaN; which should the reduced score do?
