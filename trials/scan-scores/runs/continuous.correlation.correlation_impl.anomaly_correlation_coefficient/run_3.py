import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import anomaly_correlation_coefficient as acc


def da(values, dims="x", **kwargs):
    return xr.DataArray(np.array(values, dtype=float), dims=dims, **kwargs)


def check(result, expected):
    np.testing.assert_allclose(result.values, expected, rtol=1e-7, atol=1e-12)


def basic():
    # anomalies: a = [1, 2, 4], b = [2, 1, 5]
    clim = da([10, 20, 30])
    return da([11, 22, 34]), da([12, 21, 35]), clim


def grid():
    # anomalies: a = [[1, 2], [3, 4]], b = [[2, 1], [4, 3]]
    dims = ("time", "location")
    return (
        da([[11, 12], [13, 14]], dims),
        da([[12, 11], [14, 13]], dims),
        da([10, 10], "location"),
    )


def example():
    # a = [[2, 1, -1], [1, 0, -3]], b = [[1, 2, -1], [2, 0, -2]]
    dims = ("time", "location")
    return (
        da([[12, 11, 9], [11, 10, 7]], dims),
        da([[11, 12, 9], [12, 10, 8]], dims),
        da([10, 10, 10], "location"),
    )


def test_documented_example_is_centred_by_default():
    fcst, obs, clim = example()
    result = acc(fcst, obs, clim, reduce_dims="location")
    # row 0: (33/9) / (42/9) = 33/42
    # row 1: 8 / sqrt((78/9) * 8)
    assert result.dims == ("time",)
    check(result, [33 / 42, 8 / np.sqrt(78 / 9 * 8)])


def test_example_uncentred():
    fcst, obs, clim = example()
    result = acc(fcst, obs, clim, centred=False, reduce_dims="location")
    # row 0: (2+2+1) / sqrt(6*6) = 5/6
    # row 1: (2+0+6) / sqrt(10*8) = 8/sqrt(80)
    check(result, [5 / 6, 8 / np.sqrt(80)])


def test_unweighted_centred_and_uncentred():
    fcst, obs, clim = basic()
    # means 7/3, 8/3; centred a*3 = [-4,-1,5], b*3 = [-2,-5,7]
    # r = (8+5+35) / sqrt((16+1+25)*(4+25+49)) = 48/sqrt(42*78)
    check(acc(fcst, obs, clim), 48 / np.sqrt(42 * 78))
    # uncentred: (2+2+20) / sqrt((1+4+16)*(4+1+25)) = 24/sqrt(630)
    check(acc(fcst, obs, clim, centred=False), 24 / np.sqrt(630))


def test_weighted_centred():
    fcst, obs, clim = basic()
    result = acc(fcst, obs, clim, weights=da([1, 2, 1]))
    # means 9/4, 9/4; da*4 = [-5,-1,7], db*4 = [-1,-5,11]
    # r = (5+10+77) / sqrt((25+2+49)*(1+50+121)) = 92/sqrt(76*172)
    check(result, 92 / np.sqrt(76 * 172))


def test_weighted_uncentred():
    fcst, obs, clim = basic()
    result = acc(fcst, obs, clim, centred=False, weights=da([1, 2, 1]))
    # (2+4+20) / sqrt((1+8+16)*(4+2+25)) = 26/sqrt(775)
    check(result, 26 / np.sqrt(775))


@pytest.mark.parametrize("centred", [True, False])
def test_weight_scale_does_not_matter(centred):
    fcst, obs, clim = basic()
    # weights cancel between numerator and denominator
    expected = 92 / np.sqrt(76 * 172) if centred else 26 / np.sqrt(775)
    check(acc(fcst, obs, clim, centred=centred, weights=da([0.1, 0.2, 0.1])), expected)


@pytest.mark.parametrize("centred", [True, False])
def test_zero_weight_point_is_excluded(centred):
    result = acc(
        da([1, 2, 4, 100]),
        da([2, 1, 5, -50]),
        da([0, 0, 0, 0]),
        centred=centred,
        weights=da([1, 1, 1, 0]),
    )
    # same as the three-point unweighted case
    check(result, 48 / np.sqrt(42 * 78) if centred else 24 / np.sqrt(630))


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("centred", [True, False])
def test_missing_value_in_any_input_drops_point(missing, centred):
    arrays = [[1, 2, 4, 7], [2, 1, 5, 9], [0, 0, 0, 0]]
    arrays[missing][3] = np.nan
    result = acc(*[da(v) for v in arrays], centred=centred)
    # only the first three points remain
    check(result, 48 / np.sqrt(42 * 78) if centred else 24 / np.sqrt(630))


def test_missing_values_handled_per_group():
    dims = ("g", "x")
    fcst = da([[1, 2, 4], [np.nan, np.nan, np.nan]], dims)
    obs = da([[2, 1, 5], [1, 2, 3]], dims)
    result = acc(fcst, obs, da([0, 0, 0]), reduce_dims="x")
    # group 0: 48/sqrt(42*78); group 1 has no valid points
    check(result, [48 / np.sqrt(42 * 78), np.nan])


def test_no_valid_positively_weighted_points_is_nan():
    result = acc(da([np.nan, 2, 3]), da([1, 2, 4]), da([0, 0, 0]), weights=da([1, 0, 0]))
    assert np.isnan(result.values)


def test_constant_anomaly():
    fcst, obs, clim = da([7, 7, 7]), da([6, 7, 8]), da([5, 5, 5])
    # centred: forecast anomalies all become 0 -> undefined
    assert np.isnan(acc(fcst, obs, clim).values)
    # uncentred: a = [2,2,2], b = [1,2,3]: 12 / sqrt(12*14)
    check(acc(fcst, obs, clim, centred=False), 12 / np.sqrt(12 * 14))


@pytest.mark.parametrize("centred", [True, False])
def test_zero_anomaly_is_nan(centred):
    result = acc(da([5, 5, 5]), da([6, 7, 9]), da([5, 5, 5]), centred=centred)
    assert np.isnan(result.values)


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_perfect_alignment(centred, sign):
    a = np.array([1.0, -2.0, 4.0])
    # b = +/- 3a gives +/- 3*sum(a^2) / (3*sum(a^2))
    check(acc(da(a), da(sign * 3 * a), da([0, 0, 0]), centred=centred), sign)


def test_offset_only_affects_uncentred():
    fcst, obs, clim = basic()
    # centred is unchanged by a uniform offset
    check(acc(fcst + 10, obs, clim), 48 / np.sqrt(42 * 78))
    # a = [11,12,14]: (22+12+70) / sqrt((121+144+196)*30)
    check(acc(fcst + 10, obs, clim, centred=False), 104 / np.sqrt(461 * 30))


def test_default_reduces_all_dims():
    fcst, obs, clim = grid()
    # centred: 4*0.75 / sqrt(5*5) = 0.6
    check(acc(fcst, obs, clim), 0.6)
    # uncentred: (2+2+12+12) / 30
    check(acc(fcst, obs, clim, centred=False), 28 / 30)


@pytest.mark.parametrize(
    "kwargs, dim, expected",
    [
        # each row: two points in opposite order -> -1
        ({"preserve_dims": "time"}, "time", [-1, -1]),
        ({"reduce_dims": "location"}, "time", [-1, -1]),
        # each column: a = [1,3] or [2,4], b increasing too -> +1
        ({"preserve_dims": "location"}, "location", [1, 1]),
        ({"reduce_dims": "time"}, "location", [1, 1]),
    ],
)
def test_dimension_selection(kwargs, dim, expected):
    result = acc(*grid(), **kwargs)
    assert result.dims == (dim,)
    check(result, expected)


def test_aligns_on_shared_coordinates():
    fcst = da([1, 2, 4, 100], coords={"x": [0, 1, 2, 3]})
    obs = da([-70, 2, 1, 5], coords={"x": [9, 0, 1, 2]})
    clim = da([0, 0, 0, 0, 0], coords={"x": [0, 1, 2, 3, 9]})
    # shared labels 0,1,2: a = [1,2,4], b = [2,1,5]
    check(acc(fcst, obs, clim), 48 / np.sqrt(42 * 78))


def test_dataset_with_dataarray_weights():
    fcst, obs, clim = basic()
    result = acc(
        xr.Dataset({"p": fcst, "q": fcst}),
        xr.Dataset({"p": obs, "q": fcst}),
        xr.Dataset({"p": clim, "q": clim}),
        weights=da([1, 2, 1]),
    )
    assert isinstance(result, xr.Dataset)
    # p: 92/sqrt(76*172); q: identical anomalies -> 1
    check(result["p"], 92 / np.sqrt(76 * 172))
    check(result["q"], 1)


def test_dataset_weights_apply_per_variable():
    fcst, obs, clim = basic()
    result = acc(
        xr.Dataset({"p": fcst, "q": fcst}),
        xr.Dataset({"p": obs, "q": obs}),
        xr.Dataset({"p": clim, "q": clim}),
        weights=xr.Dataset({"p": da([1, 2, 1]), "q": da([1, 1, 1])}),
    )
    # p weighted: 92/sqrt(76*172); q unweighted: 48/sqrt(42*78)
    check(result["p"], 92 / np.sqrt(76 * 172))
    check(result["q"], 48 / np.sqrt(42 * 78))


@pytest.mark.parametrize("weights", [[-1, 1, 1], [np.nan, 1, 1], [0, 0, 0]])
def test_invalid_weight_values_raise(weights):
    with pytest.raises(ValueError):
        acc(*basic(), weights=da(weights))


def test_non_xarray_weights_raise():
    with pytest.raises(TypeError):
        acc(*basic(), weights=np.array([1.0, 1.0, 1.0]))


def test_dataset_weights_with_dataarray_inputs_raise():
    with pytest.raises(TypeError):
        acc(*basic(), weights=xr.Dataset({"p": da([1, 1, 1])}))


def test_mixed_input_types_raise():
    fcst, obs, clim = basic()
    with pytest.raises(TypeError):
        acc(xr.Dataset({"p": fcst}), obs, clim)


def test_mismatched_dataset_variables_raise():
    fcst, obs, clim = basic()
    with pytest.raises(ValueError):
        acc(xr.Dataset({"p": fcst}), xr.Dataset({"q": obs}), xr.Dataset({"p": clim}))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reduce_dims": "time", "preserve_dims": "location"},
        {"preserve_dims": ["time", "location"]},
        {"preserve_dims": "all"},
        {"reduce_dims": []},
    ],
)
def test_invalid_dimension_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        acc(*grid(), **kwargs)
