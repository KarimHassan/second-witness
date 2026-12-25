import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import nse


def _da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def _grid():
    obs = _da([[1, 2, 3], [2, 4, 6]], ("s", "t"))
    fcst = _da([[1, 2, 4], [3, 4, 6]], ("s", "t"))
    return fcst, obs


def test_perfect_forecast_is_one():
    obs = _da([1, 2, 3, 4])
    # numerator = 0, so NSE = 1 - 0/5 = 1
    np.testing.assert_allclose(nse(obs.copy(), obs).values, 1.0)


def test_mean_of_obs_forecast_is_zero():
    obs = _da([1, 2, 3, 4])
    fcst = _da([2.5, 2.5, 2.5, 2.5])
    # numerator = denominator = 5, so NSE = 1 - 5/5 = 0
    np.testing.assert_allclose(nse(fcst, obs).values, 0.0, atol=1e-12)


def test_good_forecast_value():
    obs = _da([1, 2, 3, 4])
    fcst = _da([2, 2, 3, 4])
    # mean(obs) = 2.5; denom = 2.25+0.25+0.25+2.25 = 5; num = 1; 1 - 1/5 = 0.8
    np.testing.assert_allclose(nse(fcst, obs).values, 0.8)


def test_poor_forecast_is_negative():
    obs = _da([1, 2, 3, 4])
    fcst = _da([1, 2, 3, 8])
    # num = 16; denom = 5; 1 - 16/5 = -2.2
    np.testing.assert_allclose(nse(fcst, obs).values, -2.2)


def test_variance_is_taken_from_obs_not_fcst():
    obs = _da([1, 2, 3])
    fcst = _da([2, 4, 6])
    # num = 1+4+9 = 14; obs denom = 2; 1 - 14/2 = -6
    np.testing.assert_allclose(nse(fcst, obs).values, -6.0)


def test_dataarray_result_is_named_nse():
    fcst, obs = _grid()
    assert nse(fcst, obs).name == "NSE"


def test_default_reduces_all_dims():
    fcst, obs = _grid()
    result = nse(fcst, obs)
    # mean = 18/6 = 3; denom = 4+1+0+1+1+9 = 16; num = 1+1 = 2; 1 - 2/16 = 0.875
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.875)


def test_reduce_dims_t():
    fcst, obs = _grid()
    result = nse(fcst, obs, reduce_dims="t")
    # s=0: 1 - 1/2 = 0.5; s=1: 1 - 1/8 = 0.875
    assert result.dims == ("s",)
    np.testing.assert_allclose(result.values, [0.5, 0.875])


def test_reduce_dims_s():
    fcst, obs = _grid()
    result = nse(fcst, obs, reduce_dims=["s"])
    # t=0: 1 - 1/0.5 = -1; t=1: 1 - 0/2 = 1; t=2: 1 - 1/4.5 = 7/9
    assert result.dims == ("t",)
    np.testing.assert_allclose(result.values, [-1.0, 1.0, 7 / 9])


def test_preserve_dims():
    fcst, obs = _grid()
    result = nse(fcst, obs, preserve_dims=["s"])
    # same as reducing over t: [1 - 1/2, 1 - 1/8]
    assert result.dims == ("s",)
    np.testing.assert_allclose(result.values, [0.5, 0.875])


def test_documented_data_with_signature_argument_order():
    obs = _da([[1, 2, 3], [4, 5, 6]], ("y", "t"))
    fcst = obs * 1.2 + 0.1
    result = nse(fcst, obs, reduce_dims="t")
    # y=0: num = .09+.25+.49 = .83; denom = 2; 1 - .415 = 0.585
    # y=1: num = .81+1.21+1.69 = 3.71; denom = 2; 1 - 1.855 = -0.855
    np.testing.assert_allclose(result.values, [0.585, -0.855])


def test_constant_weights_do_not_change_score():
    obs = _da([1, 2, 3, 4])
    fcst = _da([2, 2, 3, 4])
    weights = _da([5, 5, 5, 5])
    # (5*1) / (5*5) = 0.2; 1 - 0.2 = 0.8
    np.testing.assert_allclose(nse(fcst, obs, weights=weights).values, 0.8)


def test_symmetric_weights():
    obs = _da([1, 2, 3])
    fcst = _da([2, 2, 5])
    weights = _da([2, 1, 2])
    # weighted and unweighted obs means are both 2
    # num = 2*1 + 1*0 + 2*4 = 10; denom = 2*1 + 0 + 2*1 = 4; 1 - 10/4 = -1.5
    np.testing.assert_allclose(nse(fcst, obs, weights=weights).values, -1.5)


def test_zero_weight_on_one_point():
    obs = _da([1, 2, 3])
    fcst = _da([2, 9, 5])
    weights = _da([1, 0, 1])
    # obs mean is 2 either way; num = 1+4 = 5; denom = 1+1 = 2; 1 - 5/2 = -1.5
    np.testing.assert_allclose(nse(fcst, obs, weights=weights).values, -1.5)


@pytest.mark.filterwarnings("error::UserWarning")
def test_negative_weights_signal_user_warning():
    obs = _da([1, 2, 3])
    fcst = _da([1, 2, 4])
    with pytest.raises(UserWarning):
        nse(fcst, obs, weights=_da([1, -1, 1]))


def test_angular_differences_wrap():
    obs = _da([80, 90, 100])
    fcst = _da([445, -270, 100])
    # circular errors = 5, 0, 0; num = 25
    # obs mean = 90; denom = 100+0+100 = 200; 1 - 25/200 = 0.875
    np.testing.assert_allclose(nse(fcst, obs, is_angular=True).values, 0.875)


def test_constant_obs_with_error_gives_negative_infinity():
    obs = _da([2, 2, 2])
    fcst = _da([1, 2, 3])
    # 1 - 2/0 = -inf
    with pytest.warns(UserWarning):
        result = nse(fcst, obs)
    assert np.isneginf(result.values)


def test_constant_obs_without_error_gives_nan():
    obs = _da([2, 2, 2])
    # 1 - 0/0 = nan
    with pytest.warns(UserWarning):
        result = nse(obs.copy(), obs)
    assert np.isnan(result.values)


def test_preserve_all_raises_key_error():
    fcst, obs = _grid()
    with pytest.raises(KeyError):
        nse(fcst, obs, preserve_dims="all")


def test_single_value_along_reduced_dim_raises_index_error():
    with pytest.raises(IndexError):
        nse(_da([1]), _da([2]), reduce_dims="t")


def test_dataset_inputs_return_dataset_per_variable():
    obs = _da([1, 2, 3, 4])
    obs_ds = xr.Dataset({"a": obs, "b": obs})
    fcst_ds = xr.Dataset({"a": _da([2, 2, 3, 4]), "b": _da([1, 2, 3, 8])})
    result = nse(fcst_ds, obs_ds)
    # a: 1 - 1/5 = 0.8; b: 1 - 16/5 = -2.2
    assert isinstance(result, xr.Dataset)
    np.testing.assert_allclose(result["a"].values, 0.8)
    np.testing.assert_allclose(result["b"].values, -2.2)


# LOOKS WRONG: the examples call nse(obs, fcst, ...), I would expect nse(fcst, obs, ...), because the signature puts fcst first and the printed values use the variance of the synthetic forecast as the denominator (first cell 0.7118 instead of 0.585).
# LOOKS WRONG: the divide-by-zero pseudocode says "n / 0 = -Inf if n == 0", I would expect "n != 0" with n / 0 = +Inf for positive n and the score 1 - Inf = -Inf, because n == 0 is already assigned NaN.

# NOT SETTLED: with non-uniform weights, should the observation mean in the denominator be the weighted mean or the unweighted mean?
# NOT SETTLED: with is_angular=True and observations spanning 0/360 degrees, should the observation mean be circular or arithmetic?
