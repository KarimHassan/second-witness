import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_expectile_score


def square(x):
    return x**2


def square_prime(x):
    return 2 * x


def da(values, dims=("time",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def score(fcst, obs, alpha, phi=square, phi_prime=square_prime, **kwargs):
    return consistent_expectile_score(fcst, obs, alpha, phi, phi_prime, **kwargs)


def test_documented_example_pointwise_and_mean():
    fcst = da([1.0, 2.0, 3.0])
    obs = da([1.5, 2.5, 2.0])
    pointwise = score(fcst, obs, 0.5, preserve_dims="all")
    # 0.5*0.5**2 = 0.125, 0.5*0.5**2 = 0.125, 0.5*1**2 = 0.5
    np.testing.assert_allclose(pointwise.values, [0.125, 0.125, 0.5])
    # (0.125 + 0.125 + 0.5) / 3 = 0.25
    np.testing.assert_allclose(score(fcst, obs, 0.5).values, 0.25)


def test_asymmetric_weighting_of_over_and_under_forecasts():
    result = score(da([3.0, 1.0]), da([1.0, 4.0]), 0.8, preserve_dims="all")
    # y<x: (1-0.8)*(1-3)**2 = 0.8; x<y: 0.8*(4-1)**2 = 7.2
    np.testing.assert_allclose(result.values, [0.8, 7.2])


def test_exponential_phi():
    result = score(da([0.0, 1.0]), da([1.0, 0.0]), 0.3, np.exp, np.exp, preserve_dims="all")
    # x=0,y=1: 0.3*(e - 1 - 1*1) = 0.3*(e-2)
    # x=1,y=0: 0.7*(1 - e - e*(-1)) = 0.7
    np.testing.assert_allclose(result.values, [0.3 * (np.e - 2), 0.7])


def test_quartic_phi_with_negative_values():
    result = score(
        da([-1.0, 2.0]),
        da([2.0, -1.0]),
        0.25,
        lambda x: x**4,
        lambda x: 4 * x**3,
        preserve_dims="all",
    )
    # x=-1,y=2: 0.25*(16 - 1 - (-4)*3) = 0.25*27 = 6.75
    # x=2,y=-1: 0.75*(1 - 16 - 32*(-3)) = 0.75*81 = 60.75
    np.testing.assert_allclose(result.values, [6.75, 60.75])


def test_non_differentiable_phi_uses_subderivative():
    result = score(da([1.0, 1.0, -1.0]), da([-2.0, 3.0, 2.0]), 0.4, np.abs, np.sign, preserve_dims="all")
    # x=1,y=-2: 0.6*(2 - 1 - 1*(-3)) = 2.4
    # x=1,y=3: 0.4*(3 - 1 - 1*2) = 0
    # x=-1,y=2: 0.4*(2 - 1 - (-1)*3) = 1.6
    np.testing.assert_allclose(result.values, [2.4, 0.0, 1.6])


def test_perfect_forecast_scores_zero():
    values = da([-3.0, 0.5, 7.0])
    result = score(values, values.copy(), 0.7, np.exp, np.exp, preserve_dims="all")
    # phi(x) - phi(x) - phi'(x)*0 = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0], atol=1e-12)


def test_adding_affine_function_to_phi_leaves_score_unchanged():
    result = score(
        da([3.0, 1.0]),
        da([1.0, 4.0]),
        0.8,
        lambda x: x**2 + 3 * x + 7,
        lambda x: 2 * x + 3,
        preserve_dims="all",
    )
    # affine terms cancel, leaving 0.2*4 = 0.8 and 0.8*9 = 7.2
    np.testing.assert_allclose(result.values, [0.8, 7.2])


@pytest.mark.parametrize(
    "kwargs, dims, expected",
    [
        # pointwise grid is [[0.25*4, 0], [0.75*9, 0.25*4]] = [[1, 0], [6.75, 1]]
        # reducing a: [(1+6.75)/2, (0+1)/2]
        ({"reduce_dims": "a"}, ("b",), [3.875, 0.5]),
        # reducing b: [(1+0)/2, (6.75+1)/2]
        ({"reduce_dims": "b"}, ("a",), [0.5, 3.875]),
        ({"preserve_dims": "a"}, ("a",), [0.5, 3.875]),
        ({"preserve_dims": "b"}, ("b",), [3.875, 0.5]),
        # (1 + 0 + 6.75 + 1)/4 = 2.1875
        ({"reduce_dims": "all"}, (), 2.1875),
        ({}, (), 2.1875),
    ],
)
def test_dimension_handling(kwargs, dims, expected):
    fcst = da([[0.0, 2.0], [4.0, 6.0]], ("a", "b"))
    obs = da([[2.0, 2.0], [1.0, 8.0]], ("a", "b"))
    result = score(fcst, obs, 0.25, **kwargs)
    assert result.dims == dims
    np.testing.assert_allclose(result.values, expected)


def test_weighted_mean():
    result = score(da([3.0, 1.0]), da([1.0, 4.0]), 0.8, weights=da([3.0, 1.0]))
    # (3*0.8 + 1*7.2) / (3+1) = 2.4
    np.testing.assert_allclose(result.values, 2.4)


def test_mean_score_is_minimised_at_the_expectile():
    obs = da([0.0, 10.0])
    # 0.8-expectile t of {0, 10}: 0.8*(10-t) = 0.2*t, so t = 8
    at_expectile = score(da([8.0, 8.0]), obs, 0.8).item()
    # (0.2*64 + 0.8*4)/2 = 8
    np.testing.assert_allclose(at_expectile, 8.0)
    for other in (7.9, 8.1):
        assert score(da([other, other]), obs, 0.8).item() > at_expectile


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_alpha_outside_open_unit_interval_raises(alpha):
    with pytest.raises(ValueError):
        score(da([1.0]), da([2.0]), alpha)


# LOOKS WRONG: the example comment calls the 0.5-expectile the "median", I would expect "mean", because the 0.5-expectile is the mean and the 0.5-quantile is the median.
# LOOKS WRONG: `preserve_dims` refers to the "consistent quantile score", I would expect "consistent expectile score", because this function scores expectiles.
# LOOKS WRONG: Returns refers to `dims`, I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.
# LOOKS WRONG: the summary cites "Geniting (2011)", I would expect "Gneiting (2011)", because that is the author named in the References.

# NOT SETTLED: the treatment of NaN in `fcst` or `obs` is not stated; should missing pairs be skipped in the mean, or should they make the mean NaN?
