import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import crps_for_ensemble


def _ens(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["member"])


def _stations():
    fcst = xr.DataArray(
        np.array([[1.0, 3.0, 7.0], [0.0, 0.0, 6.0]]),
        dims=["station", "member"],
        coords={"station": [10, 20]},
    )
    obs = xr.DataArray(np.array([4.0, 3.0]), dims=["station"], coords={"station": [10, 20]})
    return fcst, obs


def _sorted_values(result):
    # Compares component values without assuming the container or label names.
    if hasattr(result, "data_vars"):
        result = result.to_array()
    return np.sort(np.asarray(result.values, dtype=float).ravel())


def test_ecdf_hand_computed():
    result = crps_for_ensemble(_ens([1, 3, 7]), xr.DataArray(4.0), "member", method="ecdf")
    # mean|x-y| = (3+1+3)/3 = 7/3
    # ordered pair sum = 2*(2+6+4) = 24; 24/(2*9) = 4/3
    # 7/3 - 4/3 = 1
    np.testing.assert_allclose(result.values, 1.0)


def test_fair_hand_computed():
    result = crps_for_ensemble(_ens([1, 3, 7]), xr.DataArray(4.0), "member", method="fair")
    # 7/3 - 24/(2*3*2) = 7/3 - 2 = 1/3
    np.testing.assert_allclose(result.values, 1 / 3)


def test_default_method_is_ecdf():
    result = crps_for_ensemble(_ens([1, 3, 7]), xr.DataArray(4.0), "member")
    # ecdf value = 7/3 - 4/3 = 1
    np.testing.assert_allclose(result.values, 1.0)


@pytest.mark.parametrize(
    "obs, expected",
    [
        # |x-y| = 1,1,5 -> 7/3; minus 4/3 = 1
        (2.0, 1.0),
        # |x-y| = 7,5,1 -> 13/3; minus 4/3 = 3
        (8.0, 3.0),
        # |x-y| = 1,3,7 -> 11/3; minus 4/3 = 7/3
        (0.0, 7 / 3),
    ],
)
def test_ecdf_various_observations(obs, expected):
    result = crps_for_ensemble(_ens([1, 3, 7]), xr.DataArray(obs), "member")
    np.testing.assert_allclose(result.values, expected)


def test_single_member_ecdf_is_absolute_error():
    result = crps_for_ensemble(_ens([2]), xr.DataArray(5.5), "member")
    # |2-5.5| - 0/(2*1) = 3.5
    np.testing.assert_allclose(result.values, 3.5)


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_all_members_equal_observation_scores_zero(method):
    result = crps_for_ensemble(_ens([4, 4, 4]), xr.DataArray(4.0), "member", method=method)
    # all |x-y| = 0 and all |xi-xj| = 0
    np.testing.assert_allclose(result.values, 0.0)


def test_negative_values():
    result = crps_for_ensemble(_ens([-7, -3, -1]), xr.DataArray(-4.0), "member")
    # mirror image of members [1,3,7], obs 4: value 1
    np.testing.assert_allclose(result.values, 1.0)


def test_member_order_does_not_matter():
    result = crps_for_ensemble(_ens([7, 1, 3]), xr.DataArray(4.0), "member")
    # same ensemble as [1,3,7]: value 1
    np.testing.assert_allclose(result.values, 1.0)


def test_ecdf_unchanged_when_every_member_is_duplicated():
    result = crps_for_ensemble(_ens([1, 1, 3, 3, 7, 7]), xr.DataArray(4.0), "member")
    # same empirical CDF as [1,3,7]: value 1
    np.testing.assert_allclose(result.values, 1.0)


@pytest.mark.parametrize(
    "method, expected",
    [
        # station 10: 1; station 20: 3 - 24/18 = 5/3
        ("ecdf", [1.0, 5 / 3]),
        # station 10: 1/3; station 20: 3 - 24/12 = 1
        ("fair", [1 / 3, 1.0]),
    ],
)
def test_preserve_dims(method, expected):
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst, obs, "member", method=method, preserve_dims=["station"])
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, expected)


def test_member_dimension_need_not_be_last():
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst.transpose("member", "station"), obs, "member", preserve_dims=["station"])
    # per-station values 1 and 5/3
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, [1.0, 5 / 3])


@pytest.mark.parametrize(
    "method, expected",
    [
        # (1 + 5/3)/2 = 4/3
        ("ecdf", 4 / 3),
        # (1/3 + 1)/2 = 2/3
        ("fair", 2 / 3),
    ],
)
def test_reduce_all_dims(method, expected):
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst, obs, "member", method=method, reduce_dims="all")
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "method, expected",
    [
        # (3*1 + 1*5/3)/4 = 7/6
        ("ecdf", 7 / 6),
        # (3*1/3 + 1*1)/4 = 1/2
        ("fair", 0.5),
    ],
)
def test_weighted_mean(method, expected):
    fcst, obs = _stations()
    weights = xr.DataArray([3.0, 1.0], dims=["station"], coords={"station": [10, 20]})
    result = crps_for_ensemble(fcst, obs, "member", method=method, reduce_dims=["station"], weights=weights)
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "method, obs, expected",
    [
        # total=1, O=(1+5)/3=2, U=1/3, S=4/3
        ("ecdf", 2.0, [1.0, 2.0, 1 / 3, 4 / 3]),
        # total=3, O=0, U=(7+5+1)/3=13/3, S=4/3
        ("ecdf", 8.0, [3.0, 0.0, 13 / 3, 4 / 3]),
        # total=13/3-2=7/3, O=0, U=13/3, S=2
        ("fair", 8.0, [7 / 3, 0.0, 13 / 3, 2.0]),
    ],
)
def test_component_values(method, obs, expected):
    result = crps_for_ensemble(
        _ens([1, 3, 7]), xr.DataArray(obs), "member", method=method, include_components=True
    )
    np.testing.assert_allclose(_sorted_values(result), np.sort(expected), atol=1e-12)


def test_components_are_averaged_over_reduced_dims():
    fcst, obs = _stations()
    result = crps_for_ensemble(fcst, obs, "member", reduce_dims="all", include_components=True)
    # station 10: total=1, O=1, U=4/3, S=4/3
    # station 20: total=5/3, O=1, U=2, S=4/3
    # means: total=4/3, O=1, U=5/3, S=4/3
    np.testing.assert_allclose(_sorted_values(result), np.sort([4 / 3, 1.0, 5 / 3, 4 / 3]))


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        crps_for_ensemble(_ens([1, 3, 7]), xr.DataArray(4.0), "member", method="unfair")


# NOT SETTLED: NaN ensemble members, should they be dropped (with M counting only the valid members) or make that case's CRPS NaN?
# NOT SETTLED: the layout of the include_components output is not given, so what container, dimension name and component labels should it use?
