import warnings

import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import nse


def da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def grid():
    obs = da([[1, 2, 3], [11, 12, 13]], ("s", "t"))
    fcst = da([[2, 2, 3], [11, 12, 15]], ("s", "t"))
    return fcst, obs


def test_hand_computed_value_and_name():
    # mean obs = 3; SSE = 2^2 = 4; obs SS = 4+1+0+1+4 = 10; 1 - 4/10 = 0.6
    result = nse(da([1, 2, 3, 4, 7]), da([1, 2, 3, 4, 5]))
    np.testing.assert_allclose(result.values, 0.6)
    assert result.name == "NSE"


def test_perfect_forecast_is_one():
    # SSE = 0, so 1 - 0 = 1
    obs = da([1, 4, 9])
    np.testing.assert_allclose(nse(obs.copy(), obs).values, 1.0)


def test_mean_forecast_is_zero():
    # mean obs = 3; SSE = 4+1+9 = 14 = obs SS; 1 - 14/14 = 0
    obs = da([1, 2, 6])
    np.testing.assert_allclose(nse(da([3, 3, 3]), obs).values, 0.0, atol=1e-12)


def test_worse_than_mean_is_negative():
    # SSE = 4+0+4 = 8; obs SS = 2; 1 - 8/2 = -3
    np.testing.assert_allclose(nse(da([3, 2, 1]), da([1, 2, 3])).values, -3.0)


def test_reduce_dims():
    fcst, obs = grid()
    result = nse(fcst, obs, reduce_dims="t")
    # s=0: 1 - 1/2 = 0.5; s=1: 1 - 4/2 = -1
    assert result.dims == ("s",)
    np.testing.assert_allclose(result.values, [0.5, -1.0])


def test_preserve_dims():
    fcst, obs = grid()
    result = nse(fcst, obs, preserve_dims="s")
    # s=0: 1 - 1/2 = 0.5; s=1: 1 - 4/2 = -1
    assert result.dims == ("s",)
    np.testing.assert_allclose(result.values, [0.5, -1.0])


def test_default_reduces_all_dims_with_pooled_mean():
    fcst, obs = grid()
    # mean = 7; obs SS = 36+25+16+16+25+36 = 154; SSE = 1 + 4 = 5
    np.testing.assert_allclose(nse(fcst, obs).values, 1 - 5 / 154)


def test_docstring_data_first_argument_is_forecast():
    base = da([[1, 2, 3], [4, 5, 6]], ("y", "t"))
    other = base * 1.2 + 0.1
    # fcst = other, obs = base: obs SS = 2 per row
    # SSE: .09+.25+.49 = .83; .81+1.21+1.69 = 3.71
    result = nse(other, base, reduce_dims="t")
    np.testing.assert_allclose(result.values, [1 - 0.83 / 2, 1 - 3.71 / 2])
    # swapped: obs SS = 1.44 * 2 = 2.88, SSE unchanged
    swapped = nse(base, other, reduce_dims="t")
    np.testing.assert_allclose(swapped.values, [1 - 0.83 / 2.88, 1 - 3.71 / 2.88])


def test_uniform_weights_match_unweighted():
    # unweighted: 1 - 4/10 = 0.6; a constant weight cancels
    result = nse(da([1, 2, 3, 4, 7]), da([1, 2, 3, 4, 5]), weights=da([3, 3, 3, 3, 3]))
    np.testing.assert_allclose(result.values, 0.6)


def test_symmetric_weights():
    # weighted and unweighted obs means are both 2
    # num = 1*1 + 5*0 + 1*4 = 5; den = 1*1 + 5*0 + 1*1 = 2; 1 - 5/2 = -1.5
    result = nse(da([2, 2, 5]), da([1, 2, 3]), weights=da([1, 5, 1]))
    np.testing.assert_allclose(result.values, -1.5)


def test_angular_difference_wraps():
    # circular errors: 20, 0, 0, so SSE = 400
    # obs mean = 20; obs SS = 100+0+100 = 200; 1 - 400/200 = -1
    result = nse(da([350, 20, 30]), da([10, 20, 30]), is_angular=True)
    np.testing.assert_allclose(result.values, -1.0)


def test_non_angular_does_not_wrap():
    # SSE = 340^2 = 115600; obs SS = 200; 1 - 578 = -577
    result = nse(da([350, 20, 30]), da([10, 20, 30]))
    np.testing.assert_allclose(result.values, -577.0)


def test_dataset_inputs():
    fcst = xr.Dataset({"a": da([1, 2, 4]), "b": da([3, 2, 1])})
    obs = xr.Dataset({"a": da([1, 2, 3]), "b": da([1, 2, 3])})
    result = nse(fcst, obs)
    assert isinstance(result, xr.Dataset)
    # a: 1 - 1/2 = 0.5; b: 1 - 8/2 = -3
    np.testing.assert_allclose(result["a"].values, 0.5)
    np.testing.assert_allclose(result["b"].values, -3.0)


def test_mixed_types_rejected():
    with pytest.raises(Exception):
        nse(xr.Dataset({"a": da([1, 2, 4])}), da([1, 2, 3]))


def test_constant_obs_with_error_gives_negative_infinity():
    # 1 - 2/0 = -inf
    with pytest.warns(UserWarning):
        result = nse(da([1, 2, 3]), da([2, 2, 2]))
    assert np.isneginf(result.values)


def test_constant_obs_perfect_gives_nan():
    # 0/0 = nan
    with pytest.warns(UserWarning):
        result = nse(da([2, 2, 2]), da([2, 2, 2]))
    assert np.isnan(result.values)


def test_negative_weights_flagged():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning):
            nse(da([1, 2, 4]), da([1, 2, 3]), weights=da([1, -1, 1]))


def test_preserve_all_raises_key_error():
    with pytest.raises(KeyError):
        nse(da([1, 2, 4]), da([1, 2, 3]), preserve_dims="all")


def test_single_value_raises_index_error():
    with pytest.raises(IndexError):
        nse(da([1]), da([2]))


# LOOKS WRONG: the examples call nse(obs, fcst), but the signature is nse(fcst, obs); I would expect nse(fcst, obs), since the printed values treat the synthetic forecast as the observations (first element 0.7118 instead of 0.585).
# LOOKS WRONG: the divide-by-zero note says "n / 0 = NaN if n == 0" and "-Inf if n == 0"; I would expect the second condition to be n != 0 (numpy gives +inf for positive n / 0, and 1 - inf is the -inf score).

# NOT SETTLED: the equation has no weights; should the observation mean in weighted NSE be weighted or unweighted?
# NOT SETTLED: with is_angular=True, should the observation mean and deviations from it be circular or arithmetic?
