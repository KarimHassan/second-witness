import numpy as np
import pytest
import xarray as xr

from scores.continuous.consistent_impl import consistent_huber_score


def _square(x):
    return x**2


def _square_prime(x):
    return 2 * x


def _exp(x):
    return np.exp(x)


def _quartic(x):
    return x**4


def _quartic_prime(x):
    return 4 * x**3


def _da(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["time"])


def _score(fcst, obs, v, phi=_square, phi_prime=_square_prime, **kwargs):
    return consistent_huber_score(fcst, obs, v, phi, phi_prime, **kwargs)


def _grid():
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=["a", "b"], coords={"a": [0, 1], "b": [0, 1]})
    return fcst, xr.zeros_like(fcst)


def test_documented_example_pointwise():
    result = _score(_da([1, 2, 3]), _da([1.5, 2.5, 2]), 2, preserve_dims="all")
    # 0.5*(-0.5)^2=0.125; 0.5*(-0.5)^2=0.125; 0.5*1^2=0.5
    np.testing.assert_allclose(result.values, [0.125, 0.125, 0.5])


def test_documented_example_mean():
    result = _score(_da([1, 2, 3]), _da([1.5, 2.5, 2]), 2)
    # (0.125 + 0.125 + 0.5) / 3 = 0.25
    assert result.ndim == 0
    np.testing.assert_allclose(result.values, 0.25)


def test_square_phi_capped_both_directions():
    result = _score(_da([5, 1]), _da([1, 5]), 1, preserve_dims="all")
    # x=5,y=1: k=1;  0.5*(1 - 2^2 + 1*10) = 3.5
    # x=1,y=5: k=-1; 0.5*(25 - 4^2 + (-1)*2) = 3.5
    np.testing.assert_allclose(result.values, [3.5, 3.5])


def test_exp_phi_uncapped():
    result = _score(_da([1]), _da([0]), 10, _exp, _exp)
    # k=1; 0.5*(e^0 - e^1 + 1*e^1) = 0.5
    np.testing.assert_allclose(result.values, 0.5)


def test_exp_phi_capped_is_asymmetric():
    result = _score(_da([2, 0]), _da([0, 2]), 1, _exp, _exp, preserve_dims="all")
    # x=2,y=0: k=1;  0.5*(1 - e^1 + 1*e^2)
    # x=0,y=2: k=-1; 0.5*(e^2 - e^1 + (-1)*e^0)
    expected = [0.5 * (1 - np.e + np.e**2), 0.5 * (np.e**2 - np.e - 1)]
    np.testing.assert_allclose(result.values, expected)


def test_quartic_phi():
    result = _score(_da([3]), _da([0]), 1, _quartic, _quartic_prime)
    # k=1; 0.5*(0 - 1^4 + 1*4*27) = 53.5
    np.testing.assert_allclose(result.values, 53.5)


def test_quartic_phi_negative_error():
    result = _score(_da([-1]), _da([2]), 2, _quartic, _quartic_prime)
    # k=-2; 0.5*(16 - 0^4 + (-2)*(-4)) = 12
    np.testing.assert_allclose(result.values, 12.0)


def test_absolute_value_phi_uses_subderivative():
    result = _score(_da([2]), _da([-3]), 1, np.abs, np.sign)
    # k=1; 0.5*(|-3| - |-2| + 1*1) = 1
    np.testing.assert_allclose(result.values, 1.0)


def test_linear_phi_gives_zero():
    result = _score(
        _da([5, -4]),
        _da([1, 3]),
        1.5,
        lambda x: 3 * x + 2,
        lambda x: xr.full_like(x, 3.0),
        preserve_dims="all",
    )
    # 0.5*(3y+2 - (3(k+y)+2) + 3k) = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0], atol=1e-12)


def test_perfect_forecast_scores_zero():
    data = _da([-2.5, 1, 7])
    result = _score(data, data, 1, _exp, _exp, preserve_dims="all")
    # k=0; 0.5*(phi(y) - phi(y) + 0) = 0
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0], atol=1e-12)


def test_preserve_dims():
    fcst, obs = _grid()
    result = _score(fcst, obs, 10, preserve_dims="a")
    # points [[0.5, 2], [4.5, 8]]; mean over b = [1.25, 6.25]
    assert result.dims == ("a",)
    np.testing.assert_allclose(result.values, [1.25, 6.25])


def test_reduce_dims():
    fcst, obs = _grid()
    result = _score(fcst, obs, 10, reduce_dims="a")
    # mean over a: [(0.5+4.5)/2, (2+8)/2] = [2.5, 5]
    assert result.dims == ("b",)
    np.testing.assert_allclose(result.values, [2.5, 5.0])


def test_default_reduces_all_dims():
    fcst, obs = _grid()
    result = _score(fcst, obs, 10)
    # (0.5 + 2 + 4.5 + 8) / 4 = 3.75
    assert result.ndim == 0
    np.testing.assert_allclose(result.values, 3.75)


def test_weighted_mean():
    result = _score(_da([1, 2, 3]), _da([1.5, 2.5, 2]), 2, weights=_da([1, 2, 1]))
    # (1*0.125 + 2*0.125 + 1*0.5) / 4 = 0.21875
    np.testing.assert_allclose(result.values, 0.21875)


@pytest.mark.parametrize("huber_param", [0, -1.0])
def test_non_positive_huber_param_raises(huber_param):
    with pytest.raises(ValueError):
        _score(_da([1]), _da([2]), huber_param)


# LOOKS WRONG: the return description says "If `dims` is `None`", I would expect "if neither `reduce_dims` nor `preserve_dims` is given", because the signature has no `dims` argument.
# LOOKS WRONG: the summary names the tuning parameter `tuning_param`, I would expect `huber_param`, because that is the argument in the signature.

# NOT SETTLED: missing values in `fcst` or `obs`: should a NaN pair be skipped when averaging, or should it make the mean NaN?
