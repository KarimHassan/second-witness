import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import tw_crps_for_ensemble


def identity(x):
    return x


def upper_tail(x):
    return np.maximum(x, 4.0)


def lower_tail(x):
    return np.minimum(x, 2.5)


def single_case():
    fcst = xr.DataArray([1.0, 3.0, 6.0], dims=["member"])
    obs = xr.DataArray(2.0)
    return fcst, obs


def station_case():
    fcst = xr.DataArray(
        [[1.0, 3.0, 6.0], [0.0, 2.0, 4.0]],
        dims=["station", "member"],
        coords={"station": ["a", "b"]},
    )
    obs = xr.DataArray([2.0, 5.0], dims=["station"], coords={"station": ["a", "b"]})
    return fcst, obs


@pytest.mark.parametrize(
    "chain, method, expected",
    [
        # |x-y| = 1,1,4, mean 2; ordered pair sum = 2*(2+5+3) = 20
        (identity, "ecdf", 8 / 9),  # 2 - 20/(2*9)
        (identity, "fair", 1 / 3),  # 2 - 20/(2*3*2)
        # v(x) = 4,4,6; v(y) = 4; mean 2/3; pair sum = 2*(0+2+2) = 8
        (upper_tail, "ecdf", 2 / 9),  # 2/3 - 8/18
        (upper_tail, "fair", 0.0),  # 2/3 - 8/12
        # v(x) = 1,2.5,2.5; v(y) = 2; mean 2/3; pair sum = 2*(1.5+1.5+0) = 6
        (lower_tail, "ecdf", 1 / 3),  # 2/3 - 6/18
        (lower_tail, "fair", 1 / 6),  # 2/3 - 6/12
    ],
)
def test_hand_computed_values(chain, method, expected):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", chain, method=method)
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_default_method_is_ecdf():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity)
    # 2 - 20/18
    np.testing.assert_allclose(result.values, 8 / 9)


def test_chaining_func_kwargs_are_passed():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(
        fcst,
        obs,
        "member",
        lambda x, threshold: np.maximum(x, threshold),
        chaining_func_kwargs={"threshold": 4.0},
    )
    # 2/3 - 8/18
    np.testing.assert_allclose(result.values, 2 / 9)


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_constant_chaining_function_gives_zero(method):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", lambda x: x * 0.0 + 7.0, method=method)
    # every |v(a)-v(b)| = |7-7| = 0
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_member_order_and_dimension_position_do_not_matter():
    fcst = xr.DataArray([[6.0, 4.0], [1.0, 0.0], [3.0, 2.0]], dims=["member", "station"])
    obs = xr.DataArray([2.0, 5.0], dims=["station"])
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, preserve_dims=["station"])
    # station 0: 2 - 20/18 = 8/9
    # station 1: |x-y| = 1,5,3, mean 3; pair sum 16; 3 - 16/18 = 19/9
    np.testing.assert_allclose(result.values, [8 / 9, 19 / 9])


@pytest.mark.parametrize(
    "method, expected",
    [
        ("ecdf", [8 / 9, 19 / 9]),  # 2 - 20/18, 3 - 16/18
        ("fair", [1 / 3, 5 / 3]),  # 2 - 20/12, 3 - 16/12
    ],
)
def test_preserve_dims(method, expected):
    fcst, obs = station_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, method=method, preserve_dims=["station"])
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, expected)


@pytest.mark.parametrize("kwargs", [{}, {"reduce_dims": ["station"]}, {"reduce_dims": "all"}])
def test_reduction_takes_mean(kwargs):
    fcst, obs = station_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, **kwargs)
    assert result.dims == ()
    # (8/9 + 19/9) / 2
    np.testing.assert_allclose(result.values, 1.5)


def test_weighted_mean():
    fcst, obs = station_case()
    weights = xr.DataArray([3.0, 1.0], dims=["station"], coords={"station": ["a", "b"]})
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, weights=weights)
    # (3*8/9 + 1*19/9) / (3+1) = 43/36
    np.testing.assert_allclose(result.values, 43 / 36)


def test_matches_equation_on_random_data():
    rng = np.random.default_rng(1)
    fcst_values = rng.normal(size=(5, 7))
    obs_values = rng.normal(size=5)
    fcst = xr.DataArray(fcst_values, dims=["time", "member"])
    obs = xr.DataArray(obs_values, dims=["time"])
    v_x = np.maximum(fcst_values, 0.2)
    v_y = np.maximum(obs_values, 0.2)
    first = np.abs(v_x - v_y[:, None]).mean(axis=1)
    pair_sum = np.abs(v_x[:, :, None] - v_x[:, None, :]).sum(axis=(1, 2))
    for method, denominator in [("ecdf", 2 * 7 * 7), ("fair", 2 * 7 * 6)]:
        result = tw_crps_for_ensemble(
            fcst, obs, "member", lambda x: np.maximum(x, 0.2), method=method, preserve_dims="all"
        )
        np.testing.assert_allclose(result.transpose("time").values, first - pair_sum / denominator, atol=1e-12)


@pytest.mark.parametrize(
    "method, expected",
    [
        # under = (2-1)/3 = 1/3; over = (1+4)/3 = 5/3; spread = 20/18; total = 8/9
        ("ecdf", [1 / 3, 8 / 9, 10 / 9, 5 / 3]),
        # same penalties; spread = 20/12 = 5/3; total = 1/3
        ("fair", [1 / 3, 1 / 3, 5 / 3, 5 / 3]),
    ],
)
def test_include_components_values_and_warning(method, expected):
    fcst, obs = single_case()
    with pytest.warns(FutureWarning):
        result = tw_crps_for_ensemble(fcst, obs, "member", identity, method=method, include_components=True)
    assert result.size == 4
    # compared without relying on component labels, order, or the sign of the spread term
    np.testing.assert_allclose(np.sort(np.abs(result.values.ravel())), expected)


def test_invalid_method_raises():
    fcst, obs = single_case()
    with pytest.raises(ValueError):
        tw_crps_for_ensemble(fcst, obs, "member", identity, method="invalid")


# NOT SETTLED: NaN ensemble members or observations are ordinary in real data; should a NaN member be skipped (reducing M) or make that case's score NaN?
# NOT SETTLED: with include_components=True, the component labels and the sign of the spread term are not given here; what are they?
