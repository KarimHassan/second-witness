import numpy as np
import pytest
import xarray as xr

from scores.probability.crps_impl import tw_crps_for_ensemble


def identity(x):
    return x


def lower_tail_removed(x, threshold):
    return np.maximum(x, threshold)


def single_case():
    fcst = xr.DataArray([0.0, 2.0, 4.0], dims=["member"])
    obs = xr.DataArray(1.0)
    return fcst, obs


def station_case():
    fcst = xr.DataArray(
        [[0.0, 2.0, 4.0], [1.0, 1.0, 1.0]],
        dims=["station", "member"],
        coords={"station": [10, 20]},
    )
    obs = xr.DataArray([1.0, 3.0], dims=["station"], coords={"station": [10, 20]})
    return fcst, obs


@pytest.mark.parametrize(
    "method, expected",
    [
        # mean|x-y| = (1+1+3)/3 = 5/3; ordered pair sum = 2*(2+4+2) = 16
        ("ecdf", 7 / 9),  # 5/3 - 16/(2*9) = 7/9
        ("fair", 1 / 3),  # 5/3 - 16/(2*3*2) = 1/3
    ],
)
def test_identity_chaining_gives_crps(method, expected):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, method=method)
    np.testing.assert_allclose(result.values, expected)


def test_default_method_is_ecdf():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity)
    # 5/3 - 16/18 = 7/9
    np.testing.assert_allclose(result.values, 7 / 9)


@pytest.mark.parametrize(
    "method, expected",
    [
        # v(x) = [1.5, 2, 4], v(y) = 1.5; mean|v(x)-v(y)| = (0+0.5+2.5)/3 = 1
        # ordered pair sum = 2*(0.5+2.5+2) = 10
        ("ecdf", 4 / 9),  # 1 - 10/18 = 4/9
        ("fair", 1 / 6),  # 1 - 10/12 = 1/6
    ],
)
def test_threshold_chaining_applies_to_forecast_and_obs(method, expected):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(
        fcst, obs, "member", lambda x: np.maximum(x, 1.5), method=method
    )
    np.testing.assert_allclose(result.values, expected)


def test_chaining_func_kwargs_are_passed():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(
        fcst,
        obs,
        "member",
        lower_tail_removed,
        chaining_func_kwargs={"threshold": 1.5},
    )
    # same arithmetic as threshold 1.5: 1 - 10/18 = 4/9
    np.testing.assert_allclose(result.values, 4 / 9)


@pytest.mark.parametrize(
    "method, expected",
    [
        # v(x) = [1, 2, 3], v(y) = 1; mean = (0+1+2)/3 = 1; ordered pair sum = 8
        ("ecdf", 5 / 9),  # 1 - 8/18 = 5/9
        ("fair", 1 / 3),  # 1 - 8/12 = 1/3
    ],
)
def test_interval_chaining(method, expected):
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(
        fcst, obs, "member", lambda x: np.minimum(np.maximum(x, 1.0), 3.0), method=method
    )
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize(
    "method, expected",
    [
        # mean|x-y| = 1; ordered pair sum = 4
        ("ecdf", 0.5),  # 1 - 4/(2*4) = 0.5
        ("fair", 0.0),  # 1 - 4/(2*2*1) = 0
    ],
)
def test_two_member_ensemble(method, expected):
    fcst = xr.DataArray([0.0, 2.0], dims=["member"])
    result = tw_crps_for_ensemble(
        fcst, xr.DataArray(1.0), "member", identity, method=method
    )
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_everything_below_threshold_scores_zero():
    fcst, obs = single_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", lambda x: np.maximum(x, 10.0))
    # all v values equal 10, so 0 - 0 = 0
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_preserve_all_dims():
    fcst, obs = station_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, preserve_dims="all")
    assert result.dims == ("station",)
    # station 10: 7/9; station 20: |1-3| - 0 = 2
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, [7 / 9, 2.0])


@pytest.mark.parametrize(
    "kwargs", [{}, {"reduce_dims": "all"}, {"reduce_dims": ["station"]}]
)
def test_reduction_takes_mean(kwargs):
    fcst, obs = station_case()
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, **kwargs)
    assert result.dims == ()
    # (7/9 + 2)/2 = 25/18
    np.testing.assert_allclose(result.values, 25 / 18)


def test_weights_give_weighted_mean():
    fcst, obs = station_case()
    weights = xr.DataArray([1.0, 3.0], dims=["station"], coords={"station": [10, 20]})
    result = tw_crps_for_ensemble(fcst, obs, "member", identity, weights=weights)
    # (1*7/9 + 3*2)/(1+3) = 61/36
    np.testing.assert_allclose(result.values, 61 / 36)


def test_member_dimension_position_does_not_matter():
    fcst, obs = station_case()
    result = tw_crps_for_ensemble(
        fcst.transpose("member", "station"),
        obs,
        "member",
        identity,
        preserve_dims=["station"],
    )
    # station 10: 7/9; station 20: 2
    np.testing.assert_allclose(result.sel(station=[10, 20]).values, [7 / 9, 2.0])


def test_documented_example_value():
    np.random.seed(42)
    fcst = xr.DataArray(np.random.rand(10, 10), dims=["time", "ensemble"])
    obs = xr.DataArray(np.random.rand(10), dims=["time"])
    result = tw_crps_for_ensemble(fcst, obs, "ensemble", lambda x: np.maximum(x, 0.5))
    # value printed in the documentation
    np.testing.assert_allclose(result.values, 0.07993158, rtol=0, atol=5e-9)


@pytest.mark.parametrize("method", ["ecdf", "fair"])
def test_matches_brute_force_formula(method):
    x = np.array([[-1.2, 0.3, 2.5, 0.3, 4.0], [5.0, -2.0, 1.0, 0.0, 3.0]])
    y = np.array([0.7, -1.0])
    vx = np.maximum(x, 0.25)
    vy = np.maximum(y, 0.25)
    members = 5
    pairs = members**2 if method == "ecdf" else members * (members - 1)
    # mean_m |v(x_m)-v(y)| - sum_mj |v(x_m)-v(x_j)| / (2 * pairs)
    expected = np.abs(vx - vy[:, None]).mean(axis=1) - np.abs(
        vx[:, :, None] - vx[:, None, :]
    ).sum(axis=(1, 2)) / (2 * pairs)
    result = tw_crps_for_ensemble(
        xr.DataArray(x, dims=["time", "member"]),
        xr.DataArray(y, dims=["time"]),
        "member",
        lambda a: np.maximum(a, 0.25),
        method=method,
        preserve_dims=["time"],
    )
    np.testing.assert_allclose(result.values, expected)


def test_include_components_warns_and_returns_decomposition():
    fcst, obs = single_case()
    with pytest.warns(FutureWarning):
        result = tw_crps_for_ensemble(
            fcst, obs, "member", identity, include_components=True
        )
    # total = 7/9; underforecast = (1+0+0)/3 = 1/3
    # overforecast = (0+1+3)/3 = 4/3; spread = 16/18 = 8/9
    # compared without assuming labels, order or the sign of the spread term
    np.testing.assert_allclose(
        np.sort(np.abs(result.values.ravel())), [1 / 3, 7 / 9, 8 / 9, 4 / 3]
    )


def test_invalid_method_raises():
    fcst, obs = single_case()
    with pytest.raises(ValueError):
        tw_crps_for_ensemble(fcst, obs, "member", identity, method="invalid")


# NOT SETTLED: a NaN in some ensemble members is not addressed, so should the score use only the remaining members (with M reduced) or return NaN for that case?
