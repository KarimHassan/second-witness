import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_expectile_score


def square(x):
    return x**2


def square_prime(x):
    return 2 * x


def da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def grid_data():
    fcst = da([[1, 2], [3, 4]], ("s", "t"))
    obs = da([[3, 2], [0, 8]], ("s", "t"))
    return fcst, obs


def score(fcst, obs, alpha, phi=square, phi_prime=square_prime, **kwargs):
    return consistent_expectile_score(fcst, obs, alpha, phi, phi_prime, **kwargs)


def test_documented_example_mean():
    # 0.5 * [0.5^2, 0.5^2, 1^2] = [0.125, 0.125, 0.5]; mean = 0.75 / 3 = 0.25
    result = score(da([1, 2, 3]), da([1.5, 2.5, 2]), 0.5)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.25)


def test_asymmetric_weighting_pointwise():
    # x=2, y=5 (x <= y): 0.9 * (25 - 4 - 4*3) = 0.9 * 9 = 8.1
    # x=5, y=2 (y < x): 0.1 * (4 - 25 - 10*(-3)) = 0.1 * 9 = 0.9
    result = score(da([2, 5]), da([5, 2]), 0.9, preserve_dims="all")
    np.testing.assert_allclose(result.values, [8.1, 0.9])


def test_asymmetric_weighting_mean():
    # (8.1 + 0.9) / 2 = 4.5
    result = score(da([2, 5]), da([5, 2]), 0.9)
    np.testing.assert_allclose(result.values, 4.5)


def test_exponential_phi():
    # x=0, y=1: 0.3 * (e - 1 - 1*1) = 0.3 * (e - 2)
    # x=1, y=0: 0.7 * (1 - e - e*(-1)) = 0.7 * 1 = 0.7
    result = score(da([0, 1]), da([1, 0]), 0.3, np.exp, np.exp, preserve_dims="all")
    np.testing.assert_allclose(result.values, [0.3 * (np.e - 2), 0.7])


def test_quartic_phi():
    # x=1, y=2: 0.25 * (16 - 1 - 4*1) = 0.25 * 11 = 2.75
    # x=2, y=1: 0.75 * (1 - 16 - 32*(-1)) = 0.75 * 17 = 12.75
    # x=-1, y=1: 0.25 * (1 - 1 - (-4)*2) = 0.25 * 8 = 2
    result = score(
        da([1, 2, -1]),
        da([2, 1, 1]),
        0.25,
        lambda x: x**4,
        lambda x: 4 * x**3,
        preserve_dims="all",
    )
    np.testing.assert_allclose(result.values, [2.75, 12.75, 2.0])


def test_non_differentiable_phi_with_subderivative():
    # x=-1, y=2: 0.2 * (2 - 1 - (-1)*3) = 0.2 * 4 = 0.8
    # x=3, y=-2: 0.8 * (2 - 3 - 1*(-5)) = 0.8 * 4 = 3.2
    # x=1, y=4: 0.2 * (4 - 1 - 1*3) = 0
    result = score(da([-1, 3, 1]), da([2, -2, 4]), 0.2, np.abs, np.sign, preserve_dims="all")
    np.testing.assert_allclose(result.values, [0.8, 3.2, 0.0], atol=1e-12)


@pytest.mark.parametrize("alpha", [0.01, 0.5, 0.99])
def test_perfect_forecast_scores_zero(alpha):
    # y = x gives phi(x) - phi(x) - phi'(x)*0 = 0
    values = da([-3, 0, 2.5])
    result = score(values, values, alpha, np.exp, np.exp, preserve_dims="all")
    np.testing.assert_allclose(result.values, [0, 0, 0], atol=1e-12)


def test_linear_phi_scores_zero():
    # 3y+2 - (3x+2) - 3(y-x) = 0 for all x, y
    result = score(
        da([1, 5, -2]),
        da([4, 0, 7]),
        0.7,
        lambda x: 3 * x + 2,
        lambda x: 0 * x + 3,
        preserve_dims="all",
    )
    np.testing.assert_allclose(result.values, [0, 0, 0], atol=1e-12)


def test_expectile_minimises_mean_score():
    # Observations [0, 10], alpha=0.8. The expectile solves
    # 0.8 * (10 - x) / 2 = 0.2 * x / 2, so x = 8.
    # At x=8: (0.2*64 + 0.8*4) / 2 = (12.8 + 3.2) / 2 = 8
    obs = da([0, 10])
    best = score(da([8, 8]), obs, 0.8)
    np.testing.assert_allclose(best.values, 8.0)
    for other in [7.5, 8.5]:
        assert score(da([other, other]), obs, 0.8).item() > best.item()


@pytest.mark.parametrize(
    "kwargs",
    [{"preserve_dims": ["s"]}, {"reduce_dims": ["t"]}],
)
def test_reduce_over_t(kwargs):
    # pointwise: [[0.25*4, 0], [0.75*9, 0.25*16]] = [[1, 0], [6.75, 4]]
    # mean over t: [0.5, 5.375]
    result = score(*grid_data(), 0.25, **kwargs)
    assert result.dims == ("s",)
    np.testing.assert_allclose(result.values, [0.5, 5.375])


@pytest.mark.parametrize(
    "kwargs",
    [{"preserve_dims": ["t"]}, {"reduce_dims": ["s"]}],
)
def test_reduce_over_s(kwargs):
    # mean over s: [(1 + 6.75)/2, (0 + 4)/2] = [3.875, 2]
    result = score(*grid_data(), 0.25, **kwargs)
    assert result.dims == ("t",)
    np.testing.assert_allclose(result.values, [3.875, 2.0])


@pytest.mark.parametrize("kwargs", [{}, {"reduce_dims": "all"}])
def test_reduce_all(kwargs):
    # (1 + 0 + 6.75 + 4) / 4 = 2.9375
    result = score(*grid_data(), 0.25, **kwargs)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 2.9375)


def test_broadcasting_of_different_dims():
    # x=1, y=[2,4,0]: 0.5 * [1, 9, 1] = [0.5, 4.5, 0.5]
    # x=3, y=[2,4,0]: 0.5 * [1, 1, 9] = [0.5, 0.5, 4.5]
    result = score(da([1, 3], ("s",)), da([2, 4, 0]), 0.5, preserve_dims=["s", "t"])
    np.testing.assert_allclose(
        result.transpose("s", "t").values, [[0.5, 4.5, 0.5], [0.5, 0.5, 4.5]]
    )


def test_one_dimensional_weights():
    # weights over t = [1, 3]
    # s=0: (1*1 + 3*0) / 4 = 0.25; s=1: (1*6.75 + 3*4) / 4 = 4.6875
    result = score(*grid_data(), 0.25, preserve_dims=["s"], weights=da([1, 3]))
    np.testing.assert_allclose(result.values, [0.25, 4.6875])


def test_two_dimensional_weights():
    # (1*1 + 2*0 + 3*6.75 + 4*4) / 10 = 37.25 / 10 = 3.725
    weights = da([[1, 2], [3, 4]], ("s", "t"))
    result = score(*grid_data(), 0.25, weights=weights)
    np.testing.assert_allclose(result.values, 3.725)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha_raises(alpha):
    with pytest.raises(ValueError):
        score(da([1, 2]), da([2, 1]), alpha)


# LOOKS WRONG: the Returns section refers to `dims` and "`dims` is `None`", I would expect `reduce_dims`/`preserve_dims`, since the signature has no `dims` argument.
# LOOKS WRONG: `preserve_dims` is described as giving "the consistent quantile score", I would expect "expectile score", since this function scores the alpha-expectile.
# LOOKS WRONG: the citation reads "Geniting (2011)", I would expect "Gneiting (2011)", as spelled in the References section.

# NOT SETTLED: a NaN in fcst or obs could be skipped in the mean or make the reduced result NaN; which should happen?
