import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_huber_score


def square(t):
    return t**2


def square_prime(t):
    return 2 * t


def da(values, dims=("time",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def score(fcst, obs, v, phi=square, phi_prime=square_prime, **kwargs):
    return consistent_huber_score(fcst, obs, v, phi, phi_prime, **kwargs)


def grid():
    fcst = da([[1, 2], [3, 10]], ("time", "station"))
    obs = da([[1.5, 5], [2, 0]], ("time", "station"))
    return fcst, obs


def test_documented_example_mean():
    result = score(da([1, 2, 3]), da([1.5, 2.5, 2]), 2)
    # (0.125 + 0.125 + 0.5) / 3 = 0.25
    np.testing.assert_allclose(result.values, 0.25)


def test_documented_example_preserve_all():
    result = score(da([1, 2, 3]), da([1.5, 2.5, 2]), 2, preserve_dims="all")
    # 0.5*(-0.5)^2 = 0.125; 0.5*(-0.5)^2 = 0.125; 0.5*1^2 = 0.5
    np.testing.assert_allclose(result.values, [0.125, 0.125, 0.5])


def test_over_forecast_in_linear_region():
    result = score(da([5]), da([0]), 2, preserve_dims="all")
    # k = 2; 0.5*(phi(0) - phi(2) + 2*phi'(5)) = 0.5*(0 - 4 + 20) = 8
    np.testing.assert_allclose(result.values, [8.0])


def test_under_forecast_in_linear_region():
    result = score(da([0]), da([5]), 2, preserve_dims="all")
    # k = -2; 0.5*(phi(5) - phi(3) - 2*phi'(0)) = 0.5*(25 - 9 - 0) = 8
    np.testing.assert_allclose(result.values, [8.0])


def test_perfect_forecast_scores_zero():
    result = score(da([-3, 0, 4]), da([-3, 0, 4]), 1.5, preserve_dims="all")
    # k = 0; 0.5*(phi(y) - phi(y) + 0) = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0], atol=1e-12)


def test_exponential_phi():
    result = score(da([1, 3, 0]), da([0, 0, 3]), 1, phi=np.exp, phi_prime=np.exp, preserve_dims="all")
    expected = [
        0.5 * (1 - np.e + np.e),  # k=1: 0.5*(e^0 - e^1 + 1*e^1) = 0.5
        0.5 * (1 - np.e + np.exp(3)),  # k=1: 0.5*(e^0 - e^1 + 1*e^3)
        0.5 * (np.exp(3) - np.exp(2) - 1),  # k=-1: 0.5*(e^3 - e^2 - 1*e^0)
    ]
    np.testing.assert_allclose(result.values, expected)


def test_quartic_phi_quadratic_region():
    result = score(da([2]), da([1]), 3, phi=lambda t: t**4, phi_prime=lambda t: 4 * t**3, preserve_dims="all")
    # k = 1; 0.5*(1 - 16 + 1*32) = 8.5
    np.testing.assert_allclose(result.values, [8.5])


def test_adding_linear_term_to_phi_does_not_change_score():
    result = score(
        da([5, 1]),
        da([0, 1.5]),
        2,
        phi=lambda t: t**2 + 7 * t - 3,
        phi_prime=lambda t: 2 * t + 7,
        preserve_dims="all",
    )
    # linear terms cancel: -7k + 7k = 0, so scores are 8 and 0.5*(-0.5)^2 = 0.125
    np.testing.assert_allclose(result.values, [8.0, 0.125])


def test_default_reduces_all_dims():
    fcst, obs = grid()
    result = score(fcst, obs, 2)
    # pointwise: 0.125; k=-2: 0.5*(25 - 9 - 2*4) = 4; 0.5; k=2: 0.5*(0 - 4 + 2*20) = 18
    # mean = 22.625 / 4 = 5.65625
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 5.65625)


def test_reduce_dims():
    fcst, obs = grid()
    result = score(fcst, obs, 2, reduce_dims="time")
    # station 0: (0.125 + 0.5)/2 = 0.3125; station 1: (4 + 18)/2 = 11
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.values, [0.3125, 11.0])


def test_preserve_dims():
    fcst, obs = grid()
    result = score(fcst, obs, 2, preserve_dims="time")
    # time 0: (0.125 + 4)/2 = 2.0625; time 1: (0.5 + 18)/2 = 9.25
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [2.0625, 9.25])


def test_weights():
    result = score(da([1, 2, 3]), da([1.5, 2.5, 2]), 2, weights=da([1, 1, 2]))
    # (1*0.125 + 1*0.125 + 2*0.5) / (1 + 1 + 2) = 0.3125
    np.testing.assert_allclose(result.values, 0.3125)


@pytest.mark.parametrize("huber_param", [0, -1])
def test_non_positive_huber_param_raises(huber_param):
    with pytest.raises(ValueError):
        score(da([1, 2]), da([2, 3]), huber_param)


# LOOKS WRONG: the summary names the tuning parameter `tuning_param`, I would expect `huber_param`, because that is the argument in the signature.
# LOOKS WRONG: the Returns section refers to `dims`, I would expect `reduce_dims`/`preserve_dims`, because the signature has no `dims` argument.

# NOT SETTLED: missing values in fcst or obs: should NaN pairs be skipped when averaging, or should they make the mean NaN?
