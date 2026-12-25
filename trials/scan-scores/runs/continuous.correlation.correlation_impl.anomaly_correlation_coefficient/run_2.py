import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import anomaly_correlation_coefficient as acc

# Base data, with anomalies a = fcst - 10 = [2, 1, -1, 4] and b = obs - 10 = [1, 2, -1, 3].
FCST = [12.0, 11.0, 9.0, 14.0]
OBS = [11.0, 12.0, 9.0, 13.0]
CLIM = [10.0, 10.0, 10.0, 10.0]
WEIGHTS = [1.0, 2.0, 3.0, 4.0]

# sum ab = 2+2+1+12 = 17; sum a^2 = 4+1+1+16 = 22; sum b^2 = 1+4+1+9 = 15
UNCENTRED = 17 / np.sqrt(22 * 15)
# means 1.5, 1.25; a' = [.5, -.5, -2.5, 2.5]; b' = [-.25, .75, -2.25, 1.75]
# sum a'b' = 9.5; sum a'^2 = 13; sum b'^2 = 8.75
CENTRED = 9.5 / np.sqrt(13 * 8.75)
# w sum = 10; sum wab = 2+4+3+48 = 57; sum wa^2 = 4+2+3+64 = 73; sum wb^2 = 1+8+3+36 = 48
W_UNCENTRED = 57 / np.sqrt(73 * 48)
# means 1.7, 1.4; cov = 57-10*1.7*1.4 = 33.2; var a = 73-28.9 = 44.1; var b = 48-19.6 = 28.4
W_CENTRED = 33.2 / np.sqrt(44.1 * 28.4)


def da(values, dims="x", **kwargs):
    return xr.DataArray(np.array(values, dtype=float), dims=dims, **kwargs)


def two_dim():
    fcst = da([[12, 11, 9], [11, 10, 7]], ["time", "location"])
    obs = da([[11, 12, 9], [12, 10, 8]], ["time", "location"])
    clim = da([10, 10, 10], "location")
    return fcst, obs, clim


@pytest.mark.parametrize("centred, expected", [(True, CENTRED), (False, UNCENTRED)])
def test_unweighted(centred, expected):
    result = acc(da(FCST), da(OBS), da(CLIM), centred=centred)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


def test_default_is_centred():
    np.testing.assert_allclose(acc(da(FCST), da(OBS), da(CLIM)).values, CENTRED)


@pytest.mark.parametrize("centred, expected", [(True, W_CENTRED), (False, W_UNCENTRED)])
def test_weighted(centred, expected):
    result = acc(da(FCST), da(OBS), da(CLIM), centred=centred, weights=da(WEIGHTS))
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize("centred, expected", [(True, W_CENTRED), (False, W_UNCENTRED)])
def test_weight_scale_does_not_matter(centred, expected):
    result = acc(da(FCST), da(OBS), da(CLIM), centred=centred, weights=da(WEIGHTS) * 0.25)
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize("centred, expected", [(True, CENTRED), (False, UNCENTRED)])
def test_spatially_varying_climatology(centred, expected):
    # c = [1, 5, 2, 8], fcst = c + a, obs = c + b, so anomalies match the base data
    result = acc(da([3, 6, 1, 12]), da([2, 7, 1, 11]), da([1, 5, 2, 8]), centred=centred)
    np.testing.assert_allclose(result.values, expected)


def test_docstring_example_per_time():
    fcst, obs, clim = two_dim()
    result = acc(fcst, obs, clim, reduce_dims="location")
    assert result.dims == ("time",)
    # row 0: (33/9)/(42/9) = 33/42; row 1: 8/sqrt((78/9)*8)
    np.testing.assert_allclose(result.values, [33 / 42, 8 / np.sqrt(78 / 9 * 8)])


def test_preserve_dims():
    fcst, obs, clim = two_dim()
    result = acc(fcst, obs, clim, preserve_dims="time", centred=False)
    assert result.dims == ("time",)
    # row 0: a=[2,1,-1], b=[1,2,-1]: 5/6; row 1: a=[1,0,-3], b=[2,0,-2]: 8/sqrt(10*8)
    np.testing.assert_allclose(result.values, [5 / 6, 8 / np.sqrt(80)])


# a = [2,1,-1,1,0,-3], b = [1,2,-1,2,0,-2]; sum ab = 13; sum a^2 = 16; sum b^2 = 14
# mean a = 0, mean b = 1/3; centred sum b'^2 = 14 - 6/9 = 40/3
@pytest.mark.parametrize(
    "centred, expected",
    [(True, 13 / np.sqrt(16 * 40 / 3)), (False, 13 / np.sqrt(16 * 14))],
)
def test_all_dims_reduced_by_default(centred, expected):
    fcst, obs, clim = two_dim()
    result = acc(fcst, obs, clim, centred=centred)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


def test_weights_broadcast_over_preserved_dim():
    fcst, obs, clim = two_dim()
    result = acc(fcst, obs, clim, reduce_dims="location", centred=False, weights=da([1, 2, 3], "location"))
    # row 0: sum wab = 2+4+3 = 9; wa^2 = 4+2+3 = 9; wb^2 = 1+8+3 = 12
    # row 1: sum wab = 2+0+18 = 20; wa^2 = 1+0+27 = 28; wb^2 = 4+0+12 = 16
    np.testing.assert_allclose(result.values, [9 / np.sqrt(9 * 12), 20 / np.sqrt(28 * 16)])


@pytest.mark.parametrize("centred, expected", [(True, W_CENTRED), (False, W_UNCENTRED)])
def test_missing_values_are_pairwise_omitted(centred, expected):
    fcst = da(FCST + [np.nan, 100.0, -50.0])
    obs = da(OBS + [70.0, np.nan, 80.0])
    clim = da(CLIM + [10.0, 10.0, np.nan])
    result = acc(fcst, obs, clim, centred=centred, weights=da(WEIGHTS + [5, 6, 7]))
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize("centred, expected", [(True, CENTRED), (False, UNCENTRED)])
def test_zero_weight_points_are_excluded(centred, expected):
    result = acc(
        da(FCST + [500.0]),
        da(OBS + [-300.0]),
        da(CLIM + [10.0]),
        centred=centred,
        weights=da([1, 1, 1, 1, 0]),
    )
    np.testing.assert_allclose(result.values, expected)


def test_group_without_valid_points_is_nan():
    fcst = da([FCST, [np.nan] * 4], ["time", "x"])
    obs = da([OBS, OBS], ["time", "x"])
    result = acc(fcst, obs, da(CLIM), reduce_dims="x")
    np.testing.assert_allclose(result.values, [CENTRED, np.nan])


def test_group_without_positive_weight_is_nan():
    values = da([FCST, FCST], ["time", "x"])
    obs = da([OBS, OBS], ["time", "x"])
    weights = da([[1, 1, 1, 1], [0, 0, 0, 0]], ["time", "x"])
    result = acc(values, obs, da(CLIM), reduce_dims="x", weights=weights)
    np.testing.assert_allclose(result.values, [CENTRED, np.nan])


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("zero_field", ["fcst", "obs"])
def test_zero_anomaly_field_is_nan(centred, zero_field):
    fields = {"fcst": da(FCST), "obs": da(OBS)}
    fields[zero_field] = da(CLIM)
    result = acc(fields["fcst"], fields["obs"], da(CLIM), centred=centred)
    assert np.isnan(result.values)


def test_constant_anomaly_centred_is_nan():
    result = acc(da([12, 12, 12, 12]), da(OBS), da(CLIM))
    assert np.isnan(result.values)


def test_constant_anomaly_uncentred_is_defined():
    # a = [2,2,2,2]: sum ab = 2*5 = 10; sum a^2 = 16; sum b^2 = 15
    result = acc(da([12, 12, 12, 12]), da(OBS), da(CLIM), centred=False)
    np.testing.assert_allclose(result.values, 10 / np.sqrt(16 * 15))


def test_centred_ignores_uniform_offsets():
    result = acc(da(FCST) + 100, da(OBS) - 20, da(CLIM))
    np.testing.assert_allclose(result.values, CENTRED)


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_perfect_and_opposing_patterns(centred, sign):
    anomaly = da([2, 1, -1, 4])
    clim = da(CLIM)
    result = acc(clim + anomaly, clim + sign * 2 * anomaly, clim, centred=centred)
    np.testing.assert_allclose(result.values, sign)


def test_orthogonal_anomalies_give_zero():
    # a = [1,-1,1,-1], b = [1,1,-1,-1]: means 0, sum ab = 0
    result = acc(da([1, -1, 1, -1]), da([1, 1, -1, -1]), da([0, 0, 0, 0]))
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_aligns_on_shared_coordinates():
    fcst = da(FCST + [99.0], coords={"x": [0, 1, 2, 3, 4]})
    obs = da([-99.0] + OBS[::-1], coords={"x": [9, 3, 2, 1, 0]})
    clim = da(CLIM + [10.0, 10.0], coords={"x": [0, 1, 2, 3, 4, 9]})
    np.testing.assert_allclose(acc(fcst, obs, clim).values, CENTRED)


def test_dataset_inputs_with_dataarray_weights():
    fcst = xr.Dataset({"p": da(FCST), "q": da(OBS)})
    obs = xr.Dataset({"p": da(OBS), "q": da(OBS)})
    clim = xr.Dataset({"p": da(CLIM), "q": da(CLIM)})
    result = acc(fcst, obs, clim, weights=da(WEIGHTS))
    assert isinstance(result, xr.Dataset)
    np.testing.assert_allclose(result["p"].values, W_CENTRED)
    np.testing.assert_allclose(result["q"].values, 1.0)


def test_dataset_weights_apply_per_variable():
    fcst = xr.Dataset({"p": da(FCST), "q": da(FCST)})
    obs = xr.Dataset({"p": da(OBS), "q": da(OBS)})
    clim = xr.Dataset({"p": da(CLIM), "q": da(CLIM)})
    weights = xr.Dataset({"p": da(WEIGHTS), "q": da([1, 1, 1, 1])})
    result = acc(fcst, obs, clim, weights=weights)
    np.testing.assert_allclose(result["p"].values, W_CENTRED)
    np.testing.assert_allclose(result["q"].values, CENTRED)


def test_mixed_input_types_raise():
    with pytest.raises(TypeError):
        acc(da(FCST), xr.Dataset({"p": da(OBS)}), da(CLIM))


def test_non_xarray_weights_raise():
    with pytest.raises(TypeError):
        acc(da(FCST), da(OBS), da(CLIM), weights=np.array(WEIGHTS))


def test_dataset_weights_for_dataarray_inputs_raise():
    with pytest.raises(TypeError):
        acc(da(FCST), da(OBS), da(CLIM), weights=xr.Dataset({"p": da(WEIGHTS)}))


def test_dataset_variable_mismatch_raises():
    with pytest.raises(ValueError):
        acc(xr.Dataset({"p": da(FCST)}), xr.Dataset({"q": da(OBS)}), xr.Dataset({"p": da(CLIM)}))


@pytest.mark.parametrize("weights", [[1, -1, 1, 1], [1, np.nan, 1, 1], [0, 0, 0, 0]])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        acc(da(FCST), da(OBS), da(CLIM), weights=da(weights))


def test_both_dimension_arguments_raise():
    fcst, obs, clim = two_dim()
    with pytest.raises(ValueError):
        acc(fcst, obs, clim, reduce_dims="location", preserve_dims="time")


def test_preserving_all_dimensions_raises():
    fcst, obs, clim = two_dim()
    with pytest.raises(ValueError):
        acc(fcst, obs, clim, preserve_dims=["time", "location"])
