import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import anomaly_correlation_coefficient as acc


def da(values, dims="x", **kwargs):
    return xr.DataArray(np.array(values, dtype=float), dims=dims, **kwargs)


def check(result, expected):
    np.testing.assert_allclose(result.values, expected, rtol=1e-12, atol=1e-12)


def example_data():
    clim = da([10, 10, 10], "location", coords={"location": ["A", "B", "C"]})
    fcst = da([[12, 11, 9], [11, 10, 7]], ["time", "location"])
    obs = da([[11, 12, 9], [12, 10, 8]], ["time", "location"])
    return fcst, obs, clim


def weighted_data():
    # anomalies: a = [1, 2, 4], b = [2, 1, 5]
    clim = da([1, 5, 10])
    fcst = da([2, 7, 14])
    obs = da([3, 6, 15])
    weights = da([1, 2, 1])
    return fcst, obs, clim, weights


# means a = b = 9/4; a' = [-5, -1, 7]/4; b' = [-1, -5, 11]/4
# sum w a'b' = (5 + 10 + 77)/16 = 92/16
# sum w a'^2 = (25 + 2 + 49)/16 = 76/16; sum w b'^2 = (1 + 50 + 121)/16 = 172/16
WEIGHTED_CENTRED = 92 / np.sqrt(76 * 172)
# sum w ab = 2 + 4 + 20 = 26; sum w a^2 = 1 + 8 + 16 = 25; sum w b^2 = 4 + 2 + 25 = 31
WEIGHTED_UNCENTRED = 26 / np.sqrt(25 * 31)


def test_centred_is_default_and_matches_hand_calculation():
    fcst, obs, clim = example_data()
    result = acc(fcst, obs, clim, reduce_dims="location")
    # row 0: a' = [4, 1, -5]/3, b' = [1, 4, -5]/3 -> 33/42
    # row 1: a' = [5, 2, -7]/3, b' = [2, 0, -2] -> 8/sqrt((78/9) * 8)
    assert result.dims == ("time",)
    check(result, [33 / 42, 8 / np.sqrt(78 / 9 * 8)])


def test_uncentred_hand_calculation():
    fcst, obs, clim = example_data()
    result = acc(fcst, obs, clim, centred=False, reduce_dims="location")
    # row 0: a = [2, 1, -1], b = [1, 2, -1] -> 5/sqrt(6 * 6)
    # row 1: a = [1, 0, -3], b = [2, 0, -2] -> 8/sqrt(10 * 8)
    check(result, [5 / 6, 8 / np.sqrt(80)])


def test_preserve_dims():
    fcst, obs, clim = example_data()
    result = acc(fcst, obs, clim, preserve_dims="time")
    # same values as reducing over location
    assert result.dims == ("time",)
    check(result, [33 / 42, 8 / np.sqrt(78 / 9 * 8)])


@pytest.mark.parametrize(
    "centred, expected",
    [
        # sum a = 0, sum b = 2, sum ab = 13, sum a^2 = 16
        # centred sum b'^2 = 14 - 2^2/6 = 40/3
        (True, 13 / np.sqrt(16 * 40 / 3)),
        # uncentred sum b^2 = 14
        (False, 13 / np.sqrt(16 * 14)),
    ],
)
def test_default_reduces_all_dims(centred, expected):
    fcst, obs, clim = example_data()
    result = acc(fcst, obs, clim, centred=centred)
    assert result.dims == ()
    check(result, expected)


@pytest.mark.parametrize("centred, expected", [(True, WEIGHTED_CENTRED), (False, WEIGHTED_UNCENTRED)])
def test_weights(centred, expected):
    fcst, obs, clim, weights = weighted_data()
    check(acc(fcst, obs, clim, centred=centred, weights=weights), expected)


@pytest.mark.parametrize("centred, expected", [(True, WEIGHTED_CENTRED), (False, WEIGHTED_UNCENTRED)])
def test_weight_scale_does_not_matter(centred, expected):
    fcst, obs, clim, weights = weighted_data()
    # a common factor in w cancels between numerator and denominator
    check(acc(fcst, obs, clim, centred=centred, weights=weights * 0.125), expected)


@pytest.mark.parametrize("centred, expected", [(True, WEIGHTED_CENTRED), (False, WEIGHTED_UNCENTRED)])
def test_zero_weight_point_is_ignored(centred, expected):
    fcst = da([2, 7, 14, 1000])
    obs = da([3, 6, 15, -500])
    clim = da([1, 5, 10, 0])
    weights = da([1, 2, 1, 0])
    # the fourth term is multiplied by 0 in every sum and mean
    check(acc(fcst, obs, clim, centred=centred, weights=weights), expected)


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("centred, expected", [(True, WEIGHTED_CENTRED), (False, WEIGHTED_UNCENTRED)])
def test_pairwise_complete_samples(missing, centred, expected):
    inputs = [[2, 7, 14, 100], [3, 6, 15, -50], [1, 5, 10, 3]]
    inputs[missing][3] = np.nan
    fcst, obs, clim = (da(v) for v in inputs)
    weights = da([1, 2, 1, 7])
    # the fourth point is dropped, leaving the three-point weighted case
    check(acc(fcst, obs, clim, centred=centred, weights=weights), expected)


def test_constant_anomaly_centred_is_nan():
    clim = da([1, 5, 10])
    # a = [2, 2, 2], so every a' is 0
    result = acc(clim + 2, clim + da([1, 2, 3]), clim)
    assert np.isnan(result.values)


def test_constant_anomaly_uncentred_is_defined():
    clim = da([1, 5, 10])
    result = acc(clim + 2, clim + da([1, 2, 3]), clim, centred=False)
    # sum ab = 12, sum a^2 = 12, sum b^2 = 14
    check(result, 12 / np.sqrt(12 * 14))


@pytest.mark.parametrize("centred", [True, False])
def test_zero_anomaly_is_nan(centred):
    clim = da([1, 5, 10])
    # a = 0 everywhere, so the denominator is 0
    result = acc(clim, clim + da([1, 2, 3]), clim, centred=centred)
    assert np.isnan(result.values)


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_scaled_anomalies_give_plus_or_minus_one(centred, sign):
    clim = da([4, 8, 15])
    anomaly = da([-1, 2, 5])
    # b = 3 * sign * a, so the ratio is sign
    result = acc(clim + anomaly, clim + 3 * sign * anomaly, clim, centred=centred)
    check(result, sign)


def test_orthogonal_anomalies_give_zero():
    clim = da([4, 8, 15])
    # sum ab = 1 - 1 + 0 = 0
    result = acc(clim + da([1, 1, 0]), clim + da([1, -1, 0]), clim, centred=False)
    check(result, 0.0)


def test_centred_ignores_uniform_offsets():
    fcst, obs, clim, weights = weighted_data()
    # the weighted mean removes each constant offset
    check(acc(fcst + 100, obs - 30, clim, weights=weights), WEIGHTED_CENTRED)


def test_uncentred_retains_offsets():
    clim = da([10, 10, 10])
    fcst = da([13, 14, 15])
    obs = da([11, 12, 13])
    # a = [3, 4, 5], b = [1, 2, 3]: sum ab = 26, sum a^2 = 50, sum b^2 = 14
    check(acc(fcst, obs, clim, centred=False), 26 / np.sqrt(50 * 14))


def test_alignment_on_shared_coordinates():
    fcst = da([999, 2, 7, 14], coords={"x": [0, 1, 2, 3]})
    obs = da([3, 6, 15, -999], coords={"x": [1, 2, 3, 4]})
    clim = da([0, 1, 5, 10, 0], coords={"x": [0, 1, 2, 3, 4]})
    # shared x = 1, 2, 3 gives a = [1, 2, 4], b = [2, 1, 5]
    # unweighted: sum ab = 24, sum a^2 = 21, sum b^2 = 30
    check(acc(fcst, obs, clim, centred=False), 24 / np.sqrt(21 * 30))


def test_group_without_positive_weight_is_nan():
    fcst, obs, clim = example_data()
    weights = da([[1, 1, 1], [0, 0, 0]], ["time", "location"])
    result = acc(fcst, obs, clim, reduce_dims="location", weights=weights)
    # row 0 has unit weights (33/42); row 1 has no positively weighted points
    np.testing.assert_allclose(result.values, [33 / 42, np.nan], rtol=1e-12)


def test_group_without_valid_points_is_nan():
    fcst, obs, clim = example_data()
    fcst[1, :] = np.nan
    result = acc(fcst, obs, clim, reduce_dims="location")
    np.testing.assert_allclose(result.values, [33 / 42, np.nan], rtol=1e-12)


@pytest.mark.parametrize("dataset_weights", [False, True])
def test_dataset_inputs(dataset_weights):
    fcst, obs, clim, weights = weighted_data()
    fcst_ds = xr.Dataset({"p": fcst, "q": clim + da([2, 4, 8])})
    obs_ds = xr.Dataset({"p": obs, "q": clim + da([4, 2, 10])})
    clim_ds = xr.Dataset({"p": clim, "q": clim})
    w = xr.Dataset({"p": weights, "q": weights}) if dataset_weights else weights
    result = acc(fcst_ds, obs_ds, clim_ds, weights=w)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {"p", "q"}
    # q has anomalies exactly twice those of p, so the ratio is unchanged
    check(result["p"], WEIGHTED_CENTRED)
    check(result["q"], WEIGHTED_CENTRED)


def test_mixed_input_types_raise():
    fcst, obs, clim, _ = weighted_data()
    with pytest.raises(TypeError):
        acc(xr.Dataset({"p": fcst}), obs, clim)


def test_non_xarray_weights_raise():
    fcst, obs, clim, _ = weighted_data()
    with pytest.raises(TypeError):
        acc(fcst, obs, clim, weights=np.ones(3))


def test_dataset_weights_for_dataarrays_raise():
    fcst, obs, clim, weights = weighted_data()
    with pytest.raises(TypeError):
        acc(fcst, obs, clim, weights=xr.Dataset({"p": weights}))


def test_different_data_variables_raise():
    fcst, obs, clim, _ = weighted_data()
    with pytest.raises(ValueError):
        acc(xr.Dataset({"p": fcst}), xr.Dataset({"q": obs}), xr.Dataset({"p": clim}))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preserve_dims": "all"},
        {"preserve_dims": "x"},
        {"reduce_dims": "x", "preserve_dims": "x"},
        {"reduce_dims": "missing_dim"},
    ],
)
def test_invalid_dimension_arguments_raise(kwargs):
    fcst, obs, clim, _ = weighted_data()
    with pytest.raises(ValueError):
        acc(fcst, obs, clim, **kwargs)


@pytest.mark.parametrize("bad_weights", [[1, -1, 1], [1, np.nan, 1], [0, 0, 0]])
def test_invalid_weights_raise(bad_weights):
    fcst, obs, clim, _ = weighted_data()
    with pytest.raises(ValueError):
        acc(fcst, obs, clim, weights=da(bad_weights))
