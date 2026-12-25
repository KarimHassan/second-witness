import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import crps_for_ensemble


def _case(members, obs):
    """One forecast case along dimension "x"."""
    fcst = xr.DataArray([members], dims=["x", "member"], coords={"x": [0]})
    observed = xr.DataArray([obs], dims=["x"], coords={"x": [0]})
    return fcst, observed


def _score(members, obs, **kwargs):
    fcst, observed = _case(members, obs)
    return crps_for_ensemble(fcst, observed, "member", preserve_dims="all", **kwargs)


def _components(result, data_dims):
    """Map the documented terms to values, for a Dataset or a labelled DataArray."""
    if isinstance(result, xr.Dataset):
        items = {str(name): result[name] for name in result.data_vars}
    else:
        extra = [d for d in result.dims if d not in data_dims]
        assert len(extra) == 1
        items = {str(label): result.sel({extra[0]: label}) for label in result[extra[0]].values}
    assert len(items) == 4
    out = {}
    for term in ("under", "over", "spread"):
        matches = [name for name in items if term in name.lower()]
        assert len(matches) == 1
        out[term] = items.pop(matches[0])
    out["total"] = items.popitem()[1]
    return out


@pytest.mark.parametrize(
    "members, obs, method, expected",
    [
        # mean|x-y| = (1+1+4)/3 = 2; double sum = 2*(2+5+3) = 20
        ([1.0, 3.0, 6.0], 2.0, "ecdf", 8 / 9),  # 2 - 20/(2*9) = 8/9
        ([1.0, 3.0, 6.0], 2.0, "fair", 1 / 3),  # 2 - 20/(2*6) = 1/3
        # mean|x-y| = (10+6)/2 = 8; double sum = 8
        ([0.0, 4.0], 10.0, "ecdf", 7.0),  # 8 - 8/(2*4) = 7
        ([0.0, 4.0], 10.0, "fair", 6.0),  # 8 - 8/(2*2) = 6
        # mean|x-y| = (4+6)/2 = 5; double sum = 4
        ([5.0, 7.0], 1.0, "ecdf", 4.5),  # 5 - 4/8 = 4.5
        ([5.0, 7.0], 1.0, "fair", 4.0),  # 5 - 4/4 = 4
        # negative values: mean|x-y| = (3+1)/2 = 2; double sum = 8
        ([-4.0, 0.0], -1.0, "ecdf", 1.0),  # 2 - 8/8 = 1
        ([-4.0, 0.0], -1.0, "fair", 0.0),  # 2 - 8/4 = 0
    ],
)
def test_hand_computed_values(members, obs, method, expected):
    result = _score(members, obs, method=method)
    np.testing.assert_allclose(result.values, [expected], atol=1e-12)


def test_default_method_is_ecdf():
    # 2 - 20/18 = 8/9
    result = _score([1.0, 3.0, 6.0], 2.0)
    np.testing.assert_allclose(result.values, [8 / 9])


def test_single_member_ecdf_is_absolute_error():
    # |3 - 8| - 0 = 5
    result = _score([3.0], 8.0, method="ecdf")
    np.testing.assert_allclose(result.values, [5.0])


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_identical_members_equal_to_obs_score_zero(method):
    # |x-y| = 0 and |xi-xj| = 0
    result = _score([2.5, 2.5, 2.5], 2.5, method=method)
    np.testing.assert_allclose(result.values, [0.0], atol=1e-12)


def test_member_order_does_not_matter():
    # same ensemble as [1, 3, 6] with y = 2: 8/9
    result = _score([6.0, 1.0, 3.0], 2.0)
    np.testing.assert_allclose(result.values, [8 / 9])


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_matches_direct_formula_on_multidimensional_data(method):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 4, 7))
    y = rng.normal(size=(3, 4))
    fcst = xr.DataArray(x, dims=["station", "time", "ens"])
    obs = xr.DataArray(y, dims=["station", "time"])
    m = 7
    k = m**2 if method == "ecdf" else m * (m - 1)
    # mean_i |x_i - y| - sum_ij |x_i - x_j| / (2K)
    expected = np.abs(x - y[..., None]).mean(axis=-1) - np.abs(x[..., :, None] - x[..., None, :]).sum(axis=(-1, -2)) / (
        2 * k
    )

    result = crps_for_ensemble(fcst, obs, "ens", method=method, preserve_dims="all")

    np.testing.assert_allclose(result.transpose("station", "time").values, expected)


def _two_by_two():
    fcst = xr.DataArray(
        [
            [[1.0, 3.0, 6.0], [2.0, 2.0, 2.0]],
            [[0.0, 0.0, 3.0], [4.0, 4.0, 4.0]],
        ],
        dims=["station", "time", "member"],
        coords={"station": [10, 20], "time": [0, 1]},
    )
    obs = xr.DataArray(
        [[2.0, 5.0], [0.0, 3.0]],
        dims=["station", "time"],
        coords={"station": [10, 20], "time": [0, 1]},
    )
    # ecdf scores per point:
    # (10,0): 8/9 (worked above)
    # (10,1): |2-5| - 0 = 3
    # (20,0): mean|x-y| = 1; double sum = 12; 1 - 12/18 = 1/3
    # (20,1): |4-3| - 0 = 1
    return fcst, obs


def test_preserve_dims_takes_mean_over_other_dims():
    fcst, obs = _two_by_two()
    result = crps_for_ensemble(fcst, obs, "member", preserve_dims=["station"])
    # station 10: (8/9 + 3)/2 = 35/18; station 20: (1/3 + 1)/2 = 2/3
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, [35 / 18, 2 / 3])


def test_reduce_dims_takes_mean_over_named_dim():
    fcst, obs = _two_by_two()
    result = crps_for_ensemble(fcst, obs, "member", reduce_dims=["station"])
    # time 0: (8/9 + 1/3)/2 = 11/18; time 1: (3 + 1)/2 = 2
    np.testing.assert_allclose(result.sel(time=[0, 1]).values, [11 / 18, 2.0])


def test_reduce_all_dims():
    fcst, obs = _two_by_two()
    result = crps_for_ensemble(fcst, obs, "member", reduce_dims="all")
    # (8/9 + 3 + 1/3 + 1)/4 = (47/9)/4 = 47/36
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 47 / 36)


def test_weighted_mean():
    fcst, obs = _two_by_two()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    result = crps_for_ensemble(fcst, obs, "member", preserve_dims=["station"], weights=weights)
    # station 10: (1*8/9 + 3*3)/4 = 89/36; station 20: (1*1/3 + 3*1)/4 = 5/6
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, [89 / 36, 5 / 6])


@pytest.mark.parametrize(
    "method, spread, total",
    [
        ("ecdf", 10 / 9, 8 / 9),  # S = 20/18; total = 5/3 + 1/3 - 10/9
        ("fair", 5 / 3, 1 / 3),  # S = 20/12; total = 5/3 + 1/3 - 5/3
    ],
)
def test_components(method, spread, total):
    result = _score([1.0, 3.0, 6.0], 2.0, method=method, include_components=True)
    parts = _components(result, {"x"})
    # O = ((3-2) + (6-2))/3 = 5/3
    np.testing.assert_allclose(parts["over"].values, [5 / 3])
    # U = (2-1)/3 = 1/3
    np.testing.assert_allclose(parts["under"].values, [1 / 3])
    np.testing.assert_allclose(parts["spread"].values, [spread])
    np.testing.assert_allclose(parts["total"].values, [total])


def test_components_are_averaged_over_reduced_dims():
    fcst, obs = _two_by_two()
    result = crps_for_ensemble(fcst, obs, "member", reduce_dims="all", include_components=True)
    parts = _components(result, set())
    # O per point: 5/3, 0, (0+0+3)/3 = 1, 1 -> mean = (11/3)/4 = 11/12
    np.testing.assert_allclose(parts["over"].values, 11 / 12)
    # U per point: 1/3, 3, 0, 0 -> mean = (10/3)/4 = 5/6
    np.testing.assert_allclose(parts["under"].values, 5 / 6)
    # S per point: 10/9, 0, 2/3, 0 -> mean = (16/9)/4 = 4/9
    np.testing.assert_allclose(parts["spread"].values, 4 / 9)
    # total = 11/12 + 5/6 - 4/9 = 47/36
    np.testing.assert_allclose(parts["total"].values, 47 / 36)


def test_invalid_method_raises_value_error():
    fcst, obs = _case([1.0, 2.0], 1.5)
    with pytest.raises(ValueError):
        crps_for_ensemble(fcst, obs, "member", method="unknown")


# NOT SETTLED: a NaN in some ensemble members could be skipped (reducing M for that case) or make the score NaN; which is intended?
# NOT SETTLED: with neither reduce_dims nor preserve_dims given, the result could be averaged over all dimensions or kept per point; which is the default?
