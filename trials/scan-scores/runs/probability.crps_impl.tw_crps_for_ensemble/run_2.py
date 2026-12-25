import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import tw_crps_for_ensemble


def identity(x):
    return x


def clip_below(x):
    return np.maximum(x, 2.0)


def clip_above(x):
    return np.minimum(x, 2.0)


def single_case():
    fcst = xr.DataArray([1.0, 3.0, 6.0], dims=["ens"])
    obs = xr.DataArray(4.0)
    return fcst, obs


def two_cases():
    fcst = xr.DataArray(
        [[1.0, 3.0, 6.0], [0.0, 2.0, 4.0]],
        dims=["time", "ens"],
        coords={"time": [0, 1]},
    )
    obs = xr.DataArray([4.0, 0.0], dims=["time"], coords={"time": [0, 1]})
    return fcst, obs


@pytest.mark.parametrize(
    "func, method, expected",
    [
        # |x-y| = 3,1,2 (mean 2); pair double sum = 2*(2+5+3) = 20
        (identity, "ecdf", 8 / 9),  # 2 - 20/18
        (identity, "fair", 1 / 3),  # 2 - 20/12
        # v(x) = 2,3,6; v(y) = 4; mean diff 5/3; double sum = 2*(1+4+3) = 16
        (clip_below, "ecdf", 7 / 9),  # 5/3 - 16/18
        (clip_below, "fair", 1 / 3),  # 5/3 - 16/12
        # v(x) = 1,2,2; v(y) = 2; mean diff 1/3; double sum = 2*(1+1+0) = 4
        (clip_above, "ecdf", 1 / 9),  # 1/3 - 4/18
        (clip_above, "fair", 0.0),  # 1/3 - 4/12
    ],
)
def test_hand_computed_values(func, method, expected):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "ens", func, method=method)
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_default_method_is_ecdf():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "ens", identity)
    # 2 - 20/18 = 8/9
    np.testing.assert_allclose(result.values, 8 / 9)


def test_chaining_func_kwargs_are_passed():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(
        fcst,
        obs,
        "ens",
        lambda x, threshold: np.maximum(x, threshold),
        chaining_func_kwargs={"threshold": 2.0},
    )
    # 5/3 - 16/18 = 7/9
    np.testing.assert_allclose(result.values, 7 / 9)


def test_default_reduces_all_dims():
    fcst, obs = two_cases()
    result = tw_crps_for_ensemble(fcst, obs, "ens", identity)
    # case 0: 8/9
    # case 1: |x-y| mean = (0+2+4)/3 = 2; double sum = 2*(2+4+2) = 16; 2 - 16/18 = 10/9
    # mean = (8/9 + 10/9)/2 = 1
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 1.0)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["time"]}, {"preserve_dims": "all"}])
def test_preserve_dims(kwargs):
    fcst, obs = two_cases()
    result = tw_crps_for_ensemble(fcst, obs, "ens", identity, **kwargs)
    # case 0: 2 - 20/18 = 8/9; case 1: 2 - 16/18 = 10/9
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [8 / 9, 10 / 9])


def test_reduce_dims_keeps_other_dims():
    fcst, obs = two_cases()
    fcst = xr.concat([fcst, fcst + 10], dim="station")
    obs = xr.concat([obs, obs + 10], dim="station")
    result = tw_crps_for_ensemble(fcst, obs, "ens", identity, reduce_dims=["time"])
    # shifting forecast and obs by 10 leaves the score unchanged: (8/9 + 10/9)/2 = 1
    assert result.dims == ("station",)
    np.testing.assert_allclose(result.values, [1.0, 1.0])


def test_weighted_mean():
    fcst, obs = two_cases()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [0, 1]})
    result = tw_crps_for_ensemble(fcst, obs, "ens", identity, weights=weights)
    # (1*8/9 + 3*10/9) / (1+3) = (38/9)/4 = 19/18
    np.testing.assert_allclose(result.values, 19 / 18)


def test_member_order_and_dim_position_do_not_matter():
    fcst, obs = two_cases()
    shuffled = fcst.isel(ens=[2, 0, 1]).transpose("ens", "time")
    result = tw_crps_for_ensemble(shuffled, obs, "ens", identity, preserve_dims=["time"])
    # same ensembles as before: 8/9 and 10/9
    np.testing.assert_allclose(result.values, [8 / 9, 10 / 9])


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_matches_direct_evaluation_of_equation(method):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 8))
    y = rng.normal(size=5)
    vx = np.maximum(x, 0.25)
    vy = np.maximum(y, 0.25)
    m = 8
    denominator = 2 * m**2 if method == "ecdf" else 2 * m * (m - 1)
    # per case: sum|v(x_m)-v(y)|/M - sum_mj|v(x_m)-v(x_j)|/denominator
    expected = np.abs(vx - vy[:, None]).mean(axis=1) - (
        np.abs(vx[:, :, None] - vx[:, None, :]).sum(axis=(1, 2)) / denominator
    )
    result = tw_crps_for_ensemble(
        xr.DataArray(x, dims=["time", "ens"]),
        xr.DataArray(y, dims=["time"]),
        "ens",
        lambda a: np.maximum(a, 0.25),
        method=method,
        preserve_dims=["time"],
    )
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_documented_example_value():
    np.random.seed(42)
    fcst = xr.DataArray(np.random.rand(10, 10), dims=["time", "ensemble"])
    obs = xr.DataArray(np.random.rand(10), dims=["time"])
    result = tw_crps_for_ensemble(fcst, obs, "ensemble", lambda x: np.maximum(x, 0.5))
    # value printed in the documented example (8 decimal places)
    np.testing.assert_allclose(result.values, 0.07993158, rtol=0, atol=5e-9)


def test_include_components_warns_and_returns_each_term():
    fcst, obs = single_case()
    with pytest.warns(FutureWarning):
        result = tw_crps_for_ensemble(fcst, obs, "ens", clip_below, include_components=True)
    # v(x) = 2,3,6; v(y) = 4
    # underforecast = (2+1)/3 = 1; overforecast = 2/3; spread = 16/18 = 8/9
    # total = 1 + 2/3 - 8/9 = 7/9
    # compared as sorted magnitudes: labels and the sign of the spread are not documented here
    np.testing.assert_allclose(np.sort(np.abs(result.values.ravel())), [2 / 3, 7 / 9, 8 / 9, 1.0])


def test_invalid_method_raises():
    fcst, obs = single_case()
    with pytest.raises(ValueError):
        tw_crps_for_ensemble(fcst, obs, "ens", identity, method="not_a_method")


# NOT SETTLED: a NaN ensemble member could be skipped (reducing M) or make that case's score NaN; which is intended?
# NOT SETTLED: with include_components=True the spread could be reported as a positive magnitude or as a negative contribution; which sign is returned?
