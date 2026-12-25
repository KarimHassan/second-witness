import numpy as np
import pytest
import xarray as xr

from scores.continuous.hydro_impl import nse


def da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def two_station_data():
    obs = da([[1, 2, 3], [10, 20, 30]], ("s", "t"))
    fcst = da([[2, 2, 3], [10, 20, 35]], ("s", "t"))
    return fcst, obs


def test_basic_value_and_name():
    obs = da([1, 2, 3, 4, 5])
    fcst = da([1.5, 2, 2.5, 4, 6])
    result = nse(fcst, obs, reduce_dims="t")
    # num = .25+0+.25+0+1 = 1.5; mean obs = 3; den = 4+1+0+1+4 = 10
    # NSE = 1 - 1.5/10 = 0.85
    np.testing.assert_allclose(result.values, 0.85)
    assert result.name == "NSE"


def test_perfect_forecast_is_one():
    obs = da([1, 4, 9])
    # num = 0, so NSE = 1 - 0 = 1
    np.testing.assert_allclose(nse(obs.copy(), obs, reduce_dims="t").values, 1.0)


def test_mean_obs_forecast_is_zero():
    obs = da([1, 2, 3, 4, 5])
    fcst = da([3, 3, 3, 3, 3])
    # num = den = 10, so NSE = 0
    np.testing.assert_allclose(nse(fcst, obs, reduce_dims="t").values, 0.0, atol=1e-12)


def test_worse_than_mean_is_negative():
    obs = da([1, 2, 3, 4, 5])
    fcst = da([5, 4, 3, 2, 1])
    # num = 16+4+0+4+16 = 40; den = 10; NSE = 1 - 4 = -3
    np.testing.assert_allclose(nse(fcst, obs, reduce_dims="t").values, -3.0)


def test_reduce_time_uses_each_groups_own_mean():
    fcst, obs = two_station_data()
    result = nse(fcst, obs, reduce_dims=["t"])
    assert result.dims == ("s",)
    # s0: 1 - 1/2 = 0.5; s1: 1 - 25/200 = 0.875
    np.testing.assert_allclose(result.values, [0.5, 0.875])


def test_preserve_dims():
    fcst, obs = two_station_data()
    result = nse(fcst, obs, preserve_dims=["t"])
    assert result.dims == ("t",)
    # t0: obs [1,10], den = 2*4.5**2 = 40.5, num = 1
    # t1: num = 0
    # t2: obs [3,30], den = 2*13.5**2 = 364.5, num = 25
    np.testing.assert_allclose(result.values, [1 - 1 / 40.5, 1.0, 1 - 25 / 364.5])


def test_reduce_all_dims_pools_samples():
    fcst, obs = two_station_data()
    result = nse(fcst, obs, reduce_dims=["s", "t"])
    # mean obs = 66/6 = 11; den = 100+81+64+1+81+361 = 688; num = 1+25 = 26
    np.testing.assert_allclose(result.values, 1 - 26 / 688)


def test_fcst_and_obs_roles():
    obs = da([1, 2, 3])
    fcst = da([1.3, 2.5, 3.7])
    # num = .09+.25+.49 = .83; den uses obs: 1+0+1 = 2
    np.testing.assert_allclose(nse(fcst, obs, reduce_dims="t").values, 1 - 0.83 / 2)


def test_docstring_example_values_as_called():
    raw = np.array(
        [
            [[1, 2, 3], [4, 5, 6]],
            [[3, 2, 1], [6, 5, 4]],
            [[3, 2, 5], [2, 2, 6]],
            [[5, 2, 3], [4, -1, 4]],
        ]
    )
    first = xr.DataArray(raw, dims=["x", "y", "t"])
    second = first * 1.2 + 0.1
    # The example passes `first` as fcst and `second` as obs.
    # x0,y0: num = .09+.25+.49 = .83; den = 1.44*2 = 2.88; 1-.83/2.88 = .71180556
    result = nse(first, second, reduce_dims=["t"])
    expected = [
        [0.71180556, -0.28819444],
        [0.71180556, -0.28819444],
        [0.70982143, 0.85742188],
        [0.70982143, 0.93208333],
    ]
    np.testing.assert_allclose(result.transpose("x", "y").values, expected, atol=1e-7)


def test_dimension_order_does_not_matter():
    fcst, obs = two_station_data()
    result = nse(fcst.transpose("t", "s"), obs, reduce_dims="t")
    # same data as the per-station case: [0.5, 0.875]
    np.testing.assert_allclose(result.values, [0.5, 0.875])


def test_uniform_weights_match_unweighted():
    obs = da([1, 2, 3, 4, 5])
    fcst = da([1.5, 2, 2.5, 4, 6])
    weights = da([7, 7, 7, 7, 7])
    # 1 - (7*1.5)/(7*10) = 0.85
    np.testing.assert_allclose(nse(fcst, obs, reduce_dims="t", weights=weights).values, 0.85)


def test_nonuniform_weights():
    obs = da([1, 2, 3])
    fcst = da([1, 4, 3])
    weights = da([2, 1, 2])
    # weighted and unweighted obs means are both 2
    # num = 1*4 = 4; den = 2*1 + 1*0 + 2*1 = 4; NSE = 0
    result = nse(fcst, obs, reduce_dims="t", weights=weights)
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_angular_difference_wraps():
    obs = da([10, 20, 30])
    fcst = da([350, 20, 30])
    # angular errors are 20, 0, 0: num = 400
    # obs mean = 20, den = 100+0+100 = 200; NSE = 1 - 2 = -1
    result = nse(fcst, obs, reduce_dims="t", is_angular=True)
    np.testing.assert_allclose(result.values, -1.0)


def test_dataset_inputs():
    obs = xr.Dataset({"a": da([1, 2, 3]), "b": da([2, 4, 6])})
    fcst = xr.Dataset({"a": da([2, 2, 3]), "b": da([2, 4, 6])})
    result = nse(fcst, obs, reduce_dims="t")
    assert isinstance(result, xr.Dataset)
    # a: 1 - 1/2 = 0.5; b: perfect = 1
    np.testing.assert_allclose(result["a"].values, 0.5)
    np.testing.assert_allclose(result["b"].values, 1.0)


def test_constant_obs_with_error_gives_negative_infinity():
    obs = da([2, 2, 2])
    fcst = da([1, 2, 3])
    # num = 2, den = 0: 1 - 2/0 = -inf
    with pytest.warns(UserWarning):
        result = nse(fcst, obs, reduce_dims="t")
    assert np.isneginf(result.values)


def test_constant_obs_without_error_gives_nan():
    obs = da([2, 2, 2])
    # num = 0, den = 0: 0/0 = nan
    with pytest.warns(UserWarning):
        result = nse(obs.copy(), obs, reduce_dims="t")
    assert np.isnan(result.values)


def test_preserve_all_raises_key_error():
    obs = da([1, 2, 3])
    with pytest.raises(KeyError):
        nse(obs.copy(), obs, preserve_dims="all")


def test_single_sample_raises_index_error():
    obs = da([1])
    with pytest.raises(IndexError):
        nse(obs.copy(), obs, reduce_dims="t")


# LOOKS WRONG: the examples call nse(obs, fcst, ...), expected nse(fcst, obs, ...), because the signature puts fcst first and the printed values use the variance of the synthetic forecast (x0,y0 would be 0.585, not 0.7118).
# LOOKS WRONG: the pseudocode says n / 0 = -Inf if n == 0, expected -Inf if n != 0, because it contradicts the NaN line and the Raises section.
# NOT SETTLED: with weights, is the obs mean in the denominator weighted or unweighted?
# NOT SETTLED: with is_angular=True, is the obs mean arithmetic or circular, and is the obs-minus-mean difference wrapped?
