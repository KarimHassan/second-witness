import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_huber_score


def square(t):
    return t**2


def square_prime(t):
    return 2 * t


def quartic(t):
    return t**4


def quartic_prime(t):
    return 4 * t**3


def da(values, dims=("time",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def grid():
    fcst = da([[0.0, 3.0], [-4.0, 0.5]], ("a", "b"))
    obs = da([[0.0, 0.0], [0.0, 0.0]], ("a", "b"))
    return fcst, obs


def point_scores(fcst, obs, v, phi, phi_prime):
    return consistent_huber_score(da(fcst), da(obs), v, phi, phi_prime, preserve_dims="all")


def test_documented_example_pointwise_and_mean():
    fcst = da([1.0, 2.0, 3.0])
    obs = da([1.5, 2.5, 2.0])
    result = consistent_huber_score(fcst, obs, 2, square, square_prime, preserve_dims="all")
    # k = [-0.5, -0.5, 1]; phi=t^2 gives k^2/2 = [0.125, 0.125, 0.5]
    np.testing.assert_allclose(result.values, [0.125, 0.125, 0.5])
    mean = consistent_huber_score(fcst, obs, 2, square, square_prime)
    # (0.125 + 0.125 + 0.5) / 3 = 0.25
    np.testing.assert_allclose(mean.values, 0.25)
    assert mean.dims == ()


def test_square_phi_is_classical_huber_loss_both_tails():
    result = point_scores([0.0, 3.0, -4.0, 0.5], [0.0, 0.0, 0.0, 0.0], 1, square, square_prime)
    # 0; 1*3 - 1/2 = 2.5; 1*4 - 1/2 = 3.5; 0.5^2/2 = 0.125
    np.testing.assert_allclose(result.values, [0.0, 2.5, 3.5, 0.125])


def test_quartic_phi_capped_and_uncapped():
    result = point_scores([3.0, -1.0, 2.0], [1.0, 2.0, 1.5], 1, quartic, quartic_prime)
    expected = [
        46.5,  # k=1:   (1 - 2^4 + 1*4*27) / 2 = (1 - 16 + 108) / 2
        9.5,  # k=-1:  (16 - 1^4 + (-1)*(-4)) / 2 = (16 - 1 + 4) / 2
        2.53125,  # k=0.5: (5.0625 - 16 + 0.5*32) / 2
    ]
    np.testing.assert_allclose(result.values, expected)


def test_exponential_phi():
    result = point_scores([0.0], [2.0], 1, np.exp, np.exp)
    # k=-1: (e^2 - e^(2-1) + (-1)*e^0) / 2
    np.testing.assert_allclose(result.values, [(np.e**2 - np.e - 1) / 2])


def test_absolute_value_phi():
    result = point_scores([1.0], [-3.0], 10, np.abs, np.sign)
    # k=4: (|-3| - |1| + 4*1) / 2 = 3
    np.testing.assert_allclose(result.values, [3.0])


def test_fractional_huber_param():
    result = point_scores([2.0], [0.0], 0.5, square, square_prime)
    # k=0.5: (0 - 0.25 + 0.5*4) / 2 = 0.875
    np.testing.assert_allclose(result.values, [0.875])


def test_affine_phi_scores_zero():
    result = point_scores(
        [-5.0, 0.0, 7.0],
        [2.0, 1.0, -3.0],
        2,
        lambda t: 3 * t + 4,
        lambda t: xr.full_like(t, 3.0),
    )
    # 3y+4 - (3(y+k)+4) + 3k = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0], atol=1e-12)


def test_perfect_forecast_scores_zero():
    result = point_scores([-2.0, 1.0, 5.0], [-2.0, 1.0, 5.0], 1, np.exp, np.exp)
    # k=0: (phi(y) - phi(y) + 0) / 2 = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0])


def test_default_reduces_all_dims():
    fcst, obs = grid()
    result = consistent_huber_score(fcst, obs, 1, square, square_prime)
    # (0 + 2.5 + 3.5 + 0.125) / 4 = 1.53125
    np.testing.assert_allclose(result.values, 1.53125)
    assert result.dims == ()


def test_reduce_dims():
    fcst, obs = grid()
    result = consistent_huber_score(fcst, obs, 1, square, square_prime, reduce_dims="a")
    assert result.dims == ("b",)
    # [(0 + 3.5)/2, (2.5 + 0.125)/2]
    np.testing.assert_allclose(result.values, [1.75, 1.3125])


def test_preserve_dims():
    fcst, obs = grid()
    result = consistent_huber_score(fcst, obs, 1, square, square_prime, preserve_dims="a")
    assert result.dims == ("a",)
    # [(0 + 2.5)/2, (3.5 + 0.125)/2]
    np.testing.assert_allclose(result.values, [1.25, 1.8125])


def test_weighted_mean():
    fcst, obs = grid()
    weights = da([1.0, 3.0], ("b",))
    result = consistent_huber_score(fcst, obs, 1, square, square_prime, weights=weights)
    # (0*1 + 2.5*3 + 3.5*1 + 0.125*3) / (1+3+1+3) = 11.375 / 8
    np.testing.assert_allclose(result.values, 1.421875)


@pytest.mark.parametrize("huber_param", [0, -1.0])
def test_non_positive_huber_param_raises(huber_param):
    with pytest.raises(ValueError):
        consistent_huber_score(da([1.0]), da([2.0]), huber_param, square, square_prime)


def test_both_reduce_and_preserve_dims_raises():
    fcst, obs = grid()
    with pytest.raises(Exception):
        consistent_huber_score(fcst, obs, 1, square, square_prime, reduce_dims="a", preserve_dims="b")


# LOOKS WRONG: the description names the tuning parameter `tuning_param`, I would expect `huber_param`, because that is the argument in the signature.
# LOOKS WRONG: the Returns section says "If `dims` is `None`", I would expect "if neither `reduce_dims` nor `preserve_dims` is supplied", because there is no `dims` argument.

# NOT SETTLED: missing values in fcst or obs: should a NaN pair be skipped when averaging, or should it make the mean NaN?
