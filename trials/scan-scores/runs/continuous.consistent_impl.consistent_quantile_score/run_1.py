import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_quantile_score


def identity(x):
    return x


def cube(x):
    return x**3


def _data():
    coords = {"station": [10, 20], "time": [0, 1]}
    fcst = xr.DataArray([[1.0, 4.0], [3.0, 0.0]], dims=["station", "time"], coords=coords)
    obs = xr.DataArray([[3.0, 1.0], [3.0, 2.0]], dims=["station", "time"], coords=coords)
    return fcst, obs


def _check(result, expected, dims):
    assert set(result.dims) == set(dims)
    if dims:
        result = result.transpose(*dims)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12, atol=1e-12)


def test_pointwise_pinball_loss():
    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.2, identity, preserve_dims="all")
    # x=1,y=3: 0.2*(3-1)=0.4;  x=4,y=1: 0.8*(4-1)=2.4
    # x=3,y=3: 0.2*(3-3)=0;    x=0,y=2: 0.2*(2-0)=0.4
    _check(result, [[0.4, 2.4], [0.0, 0.4]], ["station", "time"])


def test_default_reduces_all_dims():
    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.2, identity)
    # (0.4 + 2.4 + 0 + 0.4) / 4 = 0.8
    _check(result, 0.8, [])


def test_reduce_dims_all():
    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.2, identity, reduce_dims="all")
    # (0.4 + 2.4 + 0 + 0.4) / 4 = 0.8
    _check(result, 0.8, [])


def test_preserve_station():
    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.2, identity, preserve_dims=["station"])
    # station 10: (0.4+2.4)/2=1.4;  station 20: (0+0.4)/2=0.2
    _check(result, [1.4, 0.2], ["station"])


def test_reduce_station():
    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.2, identity, reduce_dims=["station"])
    # time 0: (0.4+0)/2=0.2;  time 1: (2.4+0.4)/2=1.4
    _check(result, [0.2, 1.4], ["time"])


def test_weighted_mean_over_time():
    fcst, obs = _data()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    result = consistent_quantile_score(
        fcst, obs, 0.2, identity, reduce_dims=["time"], weights=weights
    )
    # station 10: (1*0.4 + 3*2.4)/4 = 1.9;  station 20: (1*0 + 3*0.4)/4 = 0.3
    _check(result, [1.9, 0.3], ["station"])


def test_weighted_mean_over_all_dims():
    fcst, obs = _data()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    result = consistent_quantile_score(fcst, obs, 0.2, identity, weights=weights)
    # (0.4 + 3*2.4 + 0 + 3*0.4) / (1+3+1+3) = 8.8/8 = 1.1
    _check(result, 1.1, [])


def test_cubic_g_with_negative_values():
    fcst = xr.DataArray([-2.0, 1.0, -3.0, -1.0], dims=["time"])
    obs = xr.DataArray([1.0, -2.0, -1.0, -3.0], dims=["time"])
    result = consistent_quantile_score(fcst, obs, 0.3, cube, preserve_dims="all")
    # 0.3*(1-(-8))=2.7;     0.7*(1-(-8))=6.3
    # 0.3*(-1-(-27))=7.8;   0.7*(-1-(-27))=18.2
    _check(result, [2.7, 6.3, 7.8, 18.2], ["time"])


def test_exponential_g():
    fcst = xr.DataArray([0.0, 1.0], dims=["time"])
    obs = xr.DataArray([1.0, 0.0], dims=["time"])
    result = consistent_quantile_score(fcst, obs, 0.25, np.exp, preserve_dims="all")
    # 0.25*(e^1-e^0);  0.75*(e^1-e^0)
    _check(result, [0.25 * (np.e - 1), 0.75 * (np.e - 1)], ["time"])


def test_threshold_step_g():
    def step(x):
        return xr.where(x >= 10, 1.0, 0.0)

    fcst = xr.DataArray([8.0, 12.0, 11.0, 2.0], dims=["time"])
    obs = xr.DataArray([12.0, 8.0, 15.0, 5.0], dims=["time"])
    result = consistent_quantile_score(fcst, obs, 0.9, step, preserve_dims="all")
    # 0.9*(1-0)=0.9;  0.1*(1-0)=0.1;  0.9*(1-1)=0;  0.9*(0-0)=0
    _check(result, [0.9, 0.1, 0.0, 0.0], ["time"])


def test_constant_g_gives_zero_score():
    def constant(x):
        return xr.full_like(x, 5.0)

    fcst, obs = _data()
    result = consistent_quantile_score(fcst, obs, 0.7, constant, preserve_dims="all")
    # g(x)-g(y) = 5-5 = 0 everywhere
    _check(result, [[0.0, 0.0], [0.0, 0.0]], ["station", "time"])


def test_perfect_forecast_scores_zero():
    _, obs = _data()
    result = consistent_quantile_score(obs.copy(), obs, 0.6, cube)
    # g(y)-g(y) = 0
    _check(result, 0.0, [])


def test_broadcasts_forecast_over_extra_dimension():
    fcst = xr.DataArray([[1.0, 2.0], [5.0, 6.0]], dims=["lead", "time"])
    obs = xr.DataArray([3.0, 4.0], dims=["time"])
    result = consistent_quantile_score(fcst, obs, 0.1, identity, preserve_dims=["lead"])
    # lead 0: (0.1*2 + 0.1*2)/2 = 0.2;  lead 1: (0.9*2 + 0.9*2)/2 = 1.8
    _check(result, [0.2, 1.8], ["lead"])


def test_mean_score_is_minimised_at_the_quantile():
    obs = xr.DataArray([1.0, 2.0, 3.0, 4.0, 5.0], dims=["time"])
    scores = [
        consistent_quantile_score(xr.full_like(obs, x), obs, 0.7, identity).item()
        for x in (3.0, 4.0, 5.0)
    ]
    # x=3: 0.7*(1+2)/5 + 0.3*(2+1)/5 = 0.60
    # x=4: 0.7*1/5 + 0.3*(3+2+1)/5 = 0.50
    # x=5: 0.3*(4+3+2+1)/5 = 0.60
    np.testing.assert_allclose(scores, [0.6, 0.5, 0.6])


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_interval_raises(alpha):
    fcst, obs = _data()
    with pytest.raises(ValueError):
        consistent_quantile_score(fcst, obs, alpha, identity)


# LOOKS WRONG: the example uses g(x) = x**2 as the "nondecreasing function g", but x**2 decreases for x < 0, so I would expect a g such as x or x**3, because with x**2 the score can be negative and is not consistent on the real line.
# LOOKS WRONG: the Returns section refers to an argument `dims` ("If `dims` is `None`"), but the signature has only `reduce_dims` and `preserve_dims`, so it should name those.

# NOT SETTLED: a NaN in some forecast or observation values could be skipped in the mean or make the mean NaN; which should a reduced score do?
# NOT SETTLED: with `weights` and no dimension reduced (preserve_dims="all"), should each pointwise score be multiplied by its weight or returned unweighted?
