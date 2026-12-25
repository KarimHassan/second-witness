import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_expectile_score


def square(x):
    return x**2


def square_prime(x):
    return 2 * x


def quartic(x):
    return x**4


def quartic_prime(x):
    return 4 * x**3


def line_data():
    fcst = xr.DataArray([1.0, 2.0, 3.0, 4.0], dims=["time"])
    obs = xr.DataArray([3.0, 0.0, 3.0, 1.0], dims=["time"])
    return fcst, obs


def grid_data():
    fcst = xr.DataArray(np.zeros((2, 2)), dims=["a", "b"])
    obs = xr.DataArray([[1.0, -2.0], [3.0, -4.0]], dims=["a", "b"])
    return fcst, obs


def test_squared_phi_asymmetric_pointwise():
    fcst, obs = line_data()
    result = consistent_expectile_score(fcst, obs, 0.2, square, square_prime, preserve_dims="all")
    # Bregman term is (y-x)^2 = [4, 4, 0, 9]
    # weights: [0.2 (y>x), 0.8 (y<x), y=x, 0.8 (y<x)] -> [0.8, 3.2, 0, 7.2]
    np.testing.assert_allclose(result.values, [0.8, 3.2, 0.0, 7.2])


def test_default_reduces_all_dims_by_mean():
    fcst, obs = line_data()
    result = consistent_expectile_score(fcst, obs, 0.2, square, square_prime)
    assert result.dims == ()
    # (0.8 + 3.2 + 0 + 7.2) / 4 = 2.8
    np.testing.assert_allclose(result.values, 2.8)


def test_quartic_phi():
    fcst, obs = line_data()
    result = consistent_expectile_score(fcst, obs, 0.7, quartic, quartic_prime, preserve_dims="all")
    # (x=1,y=3): 81 - 1 - 4*2 = 72; 0.7*72 = 50.4
    # (x=2,y=0): 0 - 16 - 32*(-2) = 48; 0.3*48 = 14.4
    # (x=3,y=3): 0
    # (x=4,y=1): 1 - 256 - 256*(-3) = 513; 0.3*513 = 153.9
    np.testing.assert_allclose(result.values, [50.4, 14.4, 0.0, 153.9])


def test_exponential_phi():
    fcst = xr.DataArray([0.0, 1.0], dims=["time"])
    obs = xr.DataArray([1.0, 0.0], dims=["time"])
    result = consistent_expectile_score(fcst, obs, 0.3, np.exp, np.exp, preserve_dims="all")
    # (x=0,y=1): e - 1 - 1*1 = e - 2; times alpha 0.3
    # (x=1,y=0): 1 - e - e*(-1) = 1; times (1 - alpha) 0.7
    np.testing.assert_allclose(result.values, [0.3 * (np.e - 2), 0.7])


def test_non_differentiable_phi_with_subderivative():
    fcst = xr.DataArray([1.0, -1.0, 2.0], dims=["time"])
    obs = xr.DataArray([-2.0, 3.0, 5.0], dims=["time"])
    result = consistent_expectile_score(fcst, obs, 0.25, np.abs, np.sign, preserve_dims="all")
    # (x=1,y=-2): 2 - 1 - 1*(-3) = 4; 0.75*4 = 3
    # (x=-1,y=3): 3 - 1 - (-1)*4 = 6; 0.25*6 = 1.5
    # (x=2,y=5): 5 - 2 - 1*3 = 0
    np.testing.assert_allclose(result.values, [3.0, 1.5, 0.0])


def test_adding_linear_function_to_phi_does_not_change_score():
    fcst, obs = line_data()
    result = consistent_expectile_score(
        fcst, obs, 0.2, lambda x: x**2 + 5 * x - 7, lambda x: 2 * x + 5, preserve_dims="all"
    )
    # linear terms cancel in phi(y)-phi(x)-phi'(x)(y-x), leaving [0.8, 3.2, 0, 7.2]
    np.testing.assert_allclose(result.values, [0.8, 3.2, 0.0, 7.2])


def test_perfect_forecast_scores_zero():
    data = xr.DataArray([-3.0, 0.5, 8.0], dims=["time"])
    result = consistent_expectile_score(data, data.copy(), 0.9, quartic, quartic_prime, preserve_dims="all")
    # y = x gives phi(x) - phi(x) - phi'(x)*0 = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0])


def test_preserve_dims():
    fcst, obs = grid_data()
    result = consistent_expectile_score(fcst, obs, 0.1, square, square_prime, preserve_dims=["a"])
    assert result.dims == ("a",)
    # pointwise: [[0.1*1, 0.9*4], [0.1*9, 0.9*16]] = [[0.1, 3.6], [0.9, 14.4]]
    # mean over b: [(0.1+3.6)/2, (0.9+14.4)/2] = [1.85, 7.65]
    np.testing.assert_allclose(result.values, [1.85, 7.65])


def test_reduce_dims():
    fcst, obs = grid_data()
    result = consistent_expectile_score(fcst, obs, 0.1, square, square_prime, reduce_dims=["a"])
    assert result.dims == ("b",)
    # mean over a: [(0.1+0.9)/2, (3.6+14.4)/2] = [0.5, 9.0]
    np.testing.assert_allclose(result.values, [0.5, 9.0])


def test_reduce_dims_all():
    fcst, obs = grid_data()
    result = consistent_expectile_score(fcst, obs, 0.1, square, square_prime, reduce_dims="all")
    assert result.dims == ()
    # (0.1 + 3.6 + 0.9 + 14.4) / 4 = 4.75
    np.testing.assert_allclose(result.values, 4.75)


def test_weighted_mean():
    fcst, obs = line_data()
    weights = xr.DataArray([1.0, 2.0, 3.0, 4.0], dims=["time"])
    result = consistent_expectile_score(fcst, obs, 0.2, square, square_prime, weights=weights)
    # (1*0.8 + 2*3.2 + 3*0 + 4*7.2) / (1+2+3+4) = 36 / 10 = 3.6
    np.testing.assert_allclose(result.values, 3.6)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_unit_interval_raises(alpha):
    fcst, obs = line_data()
    with pytest.raises(ValueError):
        consistent_expectile_score(fcst, obs, alpha, square, square_prime)


# LOOKS WRONG: the example calls the 0.5-expectile the "median", I would expect "mean", because the 0.5-expectile is the mean and the median is the 0.5-quantile.
# LOOKS WRONG: preserve_dims is described as giving the "consistent quantile score", I would expect "consistent expectile score", because this function targets expectiles.
# LOOKS WRONG: Returns refers to dimensions specified by `dims`, I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.
# LOOKS WRONG: the description cites "Geniting (2011)", I would expect "Gneiting (2011)", because that is the author named in the References.
# NOT SETTLED: handling of NaN in fcst or obs during reduction is not stated; should a missing pair be skipped in the mean or make the result NaN?
