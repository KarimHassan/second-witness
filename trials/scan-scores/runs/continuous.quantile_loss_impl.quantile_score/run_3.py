import numpy as np
import pytest
import xarray as xr

from scores.continuous.quantile_loss_impl import quantile_score


def _da(values, dims=("t", "s")):
    values = np.array(values, dtype=float)
    coords = {dim: np.arange(size) for dim, size in zip(dims, values.shape)}
    return xr.DataArray(values, dims=dims, coords=coords)


def _fcst():
    return _da([[1.0, 5.0], [2.0, 10.0]])


def _obs():
    return _da([[3.0, 2.0], [2.0, 4.0]])


# x = fcst - obs = [[-2, 3], [0, 6]]
# alpha = 0.9:
#   x=-2: 0.9*2 = 1.8;  x=3: 0.1*3 = 0.3
#   x=0:  0.9*0 = 0.0;  x=6: 0.1*6 = 0.6


def test_pointwise_values_with_preserve_all():
    result = quantile_score(_fcst(), _obs(), alpha=0.9, preserve_dims="all")
    # [[1.8, 0.3], [0.0, 0.6]] from the table above
    np.testing.assert_allclose(result.transpose("t", "s").values, [[1.8, 0.3], [0.0, 0.6]])


def test_default_reduces_all_dims():
    result = quantile_score(_fcst(), _obs(), alpha=0.9)
    assert result.dims == ()
    # (1.8 + 0.3 + 0.0 + 0.6) / 4 = 0.675
    np.testing.assert_allclose(result.values, 0.675)


def test_reduce_dims_all():
    result = quantile_score(_fcst(), _obs(), alpha=0.9, reduce_dims="all")
    assert result.dims == ()
    # 2.7 / 4 = 0.675
    np.testing.assert_allclose(result.values, 0.675)


def test_low_alpha_penalises_over_forecasts_more():
    result = quantile_score(_fcst(), _obs(), alpha=0.1)
    # x=-2: 0.1*2 = 0.2; x=3: 0.9*3 = 2.7; x=0: 0; x=6: 0.9*6 = 5.4
    # (0.2 + 2.7 + 0 + 5.4) / 4 = 2.075
    np.testing.assert_allclose(result.values, 2.075)


def test_median_is_half_mean_absolute_error():
    result = quantile_score(_fcst(), _obs(), alpha=0.5)
    # 0.5 * (2 + 3 + 0 + 6) / 4 = 1.375
    np.testing.assert_allclose(result.values, 1.375)


@pytest.mark.parametrize("alpha", [0.01, 0.3, 0.5, 0.9, 0.99])
def test_perfect_forecast_scores_zero(alpha):
    result = quantile_score(_obs(), _obs(), alpha=alpha)
    # x = 0 everywhere, so alpha * 0 = 0
    np.testing.assert_allclose(result.values, 0.0)


@pytest.mark.parametrize(
    "kwargs, dim, expected",
    [
        # t0: (1.8 + 0.3)/2 = 1.05; t1: (0.0 + 0.6)/2 = 0.3
        ({"preserve_dims": "t"}, "t", [1.05, 0.3]),
        ({"preserve_dims": ["t"]}, "t", [1.05, 0.3]),
        ({"reduce_dims": "s"}, "t", [1.05, 0.3]),
        ({"reduce_dims": ["s"]}, "t", [1.05, 0.3]),
        # s0: (1.8 + 0.0)/2 = 0.9; s1: (0.3 + 0.6)/2 = 0.45
        ({"preserve_dims": ["s"]}, "s", [0.9, 0.45]),
        ({"reduce_dims": ["t"]}, "s", [0.9, 0.45]),
    ],
)
def test_partial_reduction(kwargs, dim, expected):
    result = quantile_score(_fcst(), _obs(), alpha=0.9, **kwargs)
    assert result.dims == (dim,)
    np.testing.assert_array_equal(result[dim].values, [0, 1])
    np.testing.assert_allclose(result.values, expected)


def test_weighted_mean_over_all_dims():
    weights = _da([1.0, 3.0], dims=("s",))
    result = quantile_score(_fcst(), _obs(), alpha=0.9, weights=weights)
    # sum(w*g) = 1*1.8 + 3*0.3 + 1*0.0 + 3*0.6 = 4.5; sum(w) = 8; 4.5/8 = 0.5625
    np.testing.assert_allclose(result.values, 0.5625)


def test_weighted_mean_with_preserved_dim():
    weights = _da([1.0, 3.0], dims=("s",))
    result = quantile_score(_fcst(), _obs(), alpha=0.9, preserve_dims=["t"], weights=weights)
    # t0: (1*1.8 + 3*0.3)/4 = 0.675; t1: (1*0.0 + 3*0.6)/4 = 0.45
    np.testing.assert_allclose(result.values, [0.675, 0.45])


def test_zero_weight_excludes_point():
    weights = _da([1.0, 0.0], dims=("s",))
    result = quantile_score(_fcst(), _obs(), alpha=0.9, weights=weights)
    # only s0 counts: (1.8 + 0.0)/2 = 0.9
    np.testing.assert_allclose(result.values, 0.9)


def test_obs_broadcasts_against_extra_forecast_dim():
    fcst = _da([[1.0, 4.0], [3.0, 8.0]], dims=("t", "model"))
    obs = _da([2.0, 5.0], dims=("t",))
    result = quantile_score(fcst, obs, alpha=0.8, preserve_dims=["model"])
    # model0: x = [-1, -2] -> [0.8, 1.6], mean 1.2
    # model1: x = [2, 3] -> [0.4, 0.6], mean 0.5
    assert result.dims == ("model",)
    np.testing.assert_allclose(result.values, [1.2, 0.5])


@pytest.mark.parametrize(
    "constant, expected",
    [
        # under: 0.75*(1+2+3) = 4.5; over: 0.25*(1+...+6) = 5.25; total/10 = 0.975
        (7.0, 0.975),
        # under: 0.75*(1+2) = 2.25; over: 0.25*(1+...+7) = 7.0; total/10 = 0.925
        (8.0, 0.925),
        # under: 0.75*1 = 0.75; over: 0.25*(1+...+8) = 9.0; total/10 = 0.975
        (9.0, 0.975),
    ],
)
def test_score_is_lowest_at_target_quantile(constant, expected):
    # For obs 1..10 the 0.75-quantile is 8, so 8 has the lowest of these scores
    obs = _da(np.arange(1, 11), dims=("t",))
    fcst = xr.full_like(obs, constant)
    result = quantile_score(fcst, obs, alpha=0.75)
    np.testing.assert_allclose(result.values, expected)


def _example_data():
    coords = {
        "time": ["2024-01-01", "2024-01-02"],
        "lat": [-35, -30, -25],
        "lon": [140, 150],
    }
    dims = ["time", "lat", "lon"]
    obs = xr.DataArray(
        [[[1.0, 1.1], [2.0, 2.1], [3.0, 3.1]], [[1.5, 1.6], [2.5, 2.6], [3.5, 3.6]]],
        coords=coords,
        dims=dims,
    )
    fcst = xr.DataArray(
        [[[1.3, 1.0], [1.7, 2.7], [3.6, 3.0]], [[1.0, 1.1], [2.2, 2.7], [3.3, 3.9]]],
        coords=coords,
        dims=dims,
    )
    return fcst, obs


def test_documented_example_overall():
    fcst, obs = _example_data()
    result = quantile_score(fcst, obs, alpha=0.5)
    # sum|x| = 2.0 + 1.9 = 3.9; 0.5 * 3.9 / 12 = 0.1625
    np.testing.assert_allclose(result.values, 0.1625)


def test_documented_example_preserve_time():
    fcst, obs = _example_data()
    result = quantile_score(fcst, obs, alpha=0.5, preserve_dims=["time"])
    assert result.dims == ("time",)
    # day 1: 0.5 * 2.0 / 6 = 1/6; day 2: 0.5 * 1.9 / 6 = 0.95/6
    np.testing.assert_allclose(result.values, [1.0 / 6, 0.95 / 6])


@pytest.mark.parametrize("alpha", [-0.5, 0.0, 1.0, 1.5])
def test_alpha_outside_open_unit_interval_raises(alpha):
    with pytest.raises(ValueError):
        quantile_score(_fcst(), _obs(), alpha=alpha)


# LOOKS WRONG: "Returns" refers to a `dims` argument and what happens if it is `None`, I would expect `reduce_dims` and `preserve_dims`, because the signature has no `dims` argument.
# NOT SETTLED: a NaN in fcst or obs could be skipped in the mean or could make the result NaN; which should happen?
# NOT SETTLED: with weights and no reduced dimension (preserve_dims="all"), should each point be the unweighted score or the score multiplied by its weight?
