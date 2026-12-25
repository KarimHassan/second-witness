import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import crps_for_ensemble


def _point():
    fcst = xr.DataArray([1.0, 3.0, 6.0], dims=["member"])
    obs = xr.DataArray(2.0)
    return fcst, obs


def _stations():
    fcst = xr.DataArray(
        [[1.0, 3.0, 6.0], [4.0, 8.0, 8.0]],
        dims=["station", "member"],
        coords={"station": [101, 102]},
    )
    obs = xr.DataArray([2.0, 10.0], dims=["station"], coords={"station": [101, 102]})
    return fcst, obs


def _component_values(result):
    """All returned numbers, sorted, independent of component labels and layout."""
    if isinstance(result, xr.Dataset):
        arrays = [result[name].values.ravel() for name in result.data_vars]
    else:
        arrays = [result.values.ravel()]
    return np.sort(np.concatenate(arrays))


def test_ecdf_single_point():
    fcst, obs = _point()
    result = crps_for_ensemble(fcst, obs, "member", method="ecdf")
    # mean|x-y| = (1+1+4)/3 = 2; double sum = 2*(2+5+3) = 20
    # 2 - 20/(2*9) = 2 - 10/9 = 8/9
    np.testing.assert_allclose(result.values, 8 / 9)


def test_fair_single_point():
    fcst, obs = _point()
    result = crps_for_ensemble(fcst, obs, "member", method="fair")
    # 2 - 20/(2*3*2) = 2 - 5/3 = 1/3
    np.testing.assert_allclose(result.values, 1 / 3)


def test_default_method_is_ecdf():
    fcst, obs = _point()
    result = crps_for_ensemble(fcst, obs, "member")
    # ecdf value: 2 - 10/9 = 8/9
    np.testing.assert_allclose(result.values, 8 / 9)


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_member_order_does_not_matter(method):
    fcst = xr.DataArray([6.0, 1.0, 3.0], dims=["member"])
    result = crps_for_ensemble(fcst, xr.DataArray(2.0), "member", method=method)
    # same members as [1, 3, 6]: ecdf 8/9, fair 1/3
    expected = {"ecdf": 8 / 9, "fair": 1 / 3}[method]
    np.testing.assert_allclose(result.values, expected)


def test_single_member_ecdf_is_absolute_error():
    fcst = xr.DataArray([7.0], dims=["member"])
    result = crps_for_ensemble(fcst, xr.DataArray(2.5), "member", method="ecdf")
    # |7 - 2.5| - 0/(2*1) = 4.5
    np.testing.assert_allclose(result.values, 4.5)


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_perfect_ensemble_scores_zero(method):
    fcst = xr.DataArray([5.0, 5.0, 5.0], dims=["member"])
    result = crps_for_ensemble(fcst, xr.DataArray(5.0), "member", method=method)
    # all |x-y| = 0 and all |x_i-x_j| = 0
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_negative_values():
    fcst = xr.DataArray([-4.0, 0.0], dims=["member"])
    result = crps_for_ensemble(fcst, xr.DataArray(-1.0), "member", method="ecdf")
    # mean|x-y| = (3+1)/2 = 2; double sum = 8; 2 - 8/(2*4) = 1
    np.testing.assert_allclose(result.values, 1.0)


@pytest.mark.parametrize(
    "method, expected",
    [
        # station a: 8/9; station b: 10/3 - 16/18 = 22/9
        ("ecdf", [8 / 9, 22 / 9]),
        # station a: 1/3; station b: 10/3 - 16/12 = 2
        ("fair", [1 / 3, 2.0]),
    ],
)
def test_preserve_all_dims(method, expected):
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst, obs, "member", method=method, preserve_dims="all")
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=[101, 102]).values, expected)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("ecdf", 5 / 3),  # (8/9 + 22/9)/2 = 15/9
        ("fair", 7 / 6),  # (1/3 + 2)/2 = 7/6
    ],
)
def test_reduce_all_dims(method, expected):
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst, obs, "member", method=method, reduce_dims="all")
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


def test_reduce_and_preserve_named_dims():
    fcst, obs = _stations()
    fcst = xr.concat([fcst, fcst], dim="time")
    obs = xr.concat([obs, obs], dim="time")
    reduced = crps_for_ensemble(fcst, obs, "member", reduce_dims=["time"])
    preserved = crps_for_ensemble(fcst, obs, "member", preserve_dims=["station"])
    # identical times, so the time mean is the per-station value: 8/9, 22/9
    np.testing.assert_allclose(reduced.sel(station=[101, 102]).values, [8 / 9, 22 / 9])
    np.testing.assert_allclose(preserved.sel(station=[101, 102]).values, [8 / 9, 22 / 9])


def test_member_dim_first():
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst.transpose("member", "station"), obs, "member", preserve_dims="all")
    # per-station ecdf: 8/9, 22/9
    np.testing.assert_allclose(result.sel(station=[101, 102]).values, [8 / 9, 22 / 9])


@pytest.mark.parametrize(
    "method, expected",
    [
        ("ecdf", 37 / 18),  # (1*8/9 + 3*22/9)/4 = 74/36
        ("fair", 19 / 12),  # (1*1/3 + 3*2)/4 = 19/12
    ],
)
def test_weighted_mean(method, expected):
    fcst, obs = _stations()
    weights = xr.DataArray([1.0, 3.0], dims=["station"], coords={"station": [101, 102]})
    result = crps_for_ensemble(fcst, obs, "member", method=method, weights=weights, reduce_dims="all")
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "method, expected",
    [
        # total 8/9, under (2-1)/3 = 1/3, over (1+4)/3 = 5/3, spread 20/18 = 10/9
        ("ecdf", [8 / 9, 1 / 3, 5 / 3, 10 / 9]),
        # total 1/3, under 1/3, over 5/3, spread 20/12 = 5/3
        ("fair", [1 / 3, 1 / 3, 5 / 3, 5 / 3]),
    ],
)
def test_components_single_point(method, expected):
    fcst, obs = _point()
    result = crps_for_ensemble(fcst, obs, "member", method=method, include_components=True)
    values = _component_values(result)
    assert values.size == 4
    np.testing.assert_allclose(values, np.sort(expected))


@pytest.mark.parametrize(
    "method, expected",
    [
        # total (8/9+22/9)/2 = 5/3, under (1/3+10/3)/2 = 11/6,
        # over (5/3+0)/2 = 5/6, spread (10/9+8/9)/2 = 1
        ("ecdf", [5 / 3, 11 / 6, 5 / 6, 1.0]),
        # total (1/3+2)/2 = 7/6, under 11/6, over 5/6, spread (5/3+4/3)/2 = 3/2
        ("fair", [7 / 6, 11 / 6, 5 / 6, 3 / 2]),
    ],
)
def test_components_reduced(method, expected):
    fcst, obs = _stations()
    result = crps_for_ensemble(
        fcst, obs, "member", method=method, include_components=True, reduce_dims="all"
    )
    values = _component_values(result)
    assert values.size == 4
    np.testing.assert_allclose(values, np.sort(expected))


def test_invalid_method_raises():
    fcst, obs = _point()
    with pytest.raises(ValueError):
        crps_for_ensemble(fcst, obs, "member", method="unbiased")


# NOT SETTLED: a NaN ensemble member may be skipped (reducing M) or make that point's score NaN; which is intended?
# NOT SETTLED: the layout and labels of the include_components output are not given; what are they, so that under- and overforecast can be checked individually?
