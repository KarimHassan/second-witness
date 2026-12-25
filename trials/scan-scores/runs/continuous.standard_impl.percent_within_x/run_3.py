import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import percent_within_x


def _da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def _check(result, expected, dims=()):
    if dims:
        result = result.transpose(*dims)
    assert result.dims == tuple(dims)
    np.testing.assert_allclose(result.values, np.array(expected, dtype=float), rtol=0, atol=1e-8)


def _example_data():
    obs = xr.DataArray(
        np.array(
            [
                [[1, 2, 3], [4, 5, 6]],
                [[3, 2, 1], [6, 5, 4]],
                [[3, 2, 5], [2, 2, 6]],
                [[5, 2, 3], [4, -1, 4]],
            ]
        ),
        dims=["x", "y", "t"],
    )
    return obs * 1.2 + 0.1, obs


def test_documented_example_reduce_time():
    fcst, obs = _example_data()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["t"])
    # |error| = |0.2*obs + 0.1| <= 0.5 holds when -3 <= obs <= 2
    # x0: [1,2,3] -> 2/3, [4,5,6] -> 0/3
    # x1: [3,2,1] -> 2/3, [6,5,4] -> 0/3
    # x2: [3,2,5] -> 1/3, [2,2,6] -> 2/3
    # x3: [5,2,3] -> 1/3, [4,-1,4] -> 1/3
    expected = [[200 / 3, 0], [200 / 3, 0], [100 / 3, 200 / 3], [100 / 3, 100 / 3]]
    _check(result, expected, ("x", "y"))


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        # t0: 2/8, t1: 6/8, t2: 1/8
        (True, [25.0, 75.0, 12.5]),
        # errors equal to 0.5 (obs=2) drop out: 1/8 each
        (False, [12.5, 12.5, 12.5]),
    ],
)
def test_documented_example_reduce_space(inclusive, expected):
    fcst, obs = _example_data()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["x", "y"], is_inclusive=inclusive)
    _check(result, expected, ("t",))


def test_default_reduces_all_dims():
    fcst, obs = _example_data()
    result = percent_within_x(fcst, obs, 0.5)
    # (2 + 6 + 1) / 24 * 100 = 37.5
    _check(result, 37.5)


def test_preserve_dims_matches_complementary_reduction():
    fcst, obs = _example_data()
    result = percent_within_x(fcst, obs, 0.5, preserve_dims=["t"])
    # t0: 2/8, t1: 6/8, t2: 1/8
    _check(result, [25.0, 75.0, 12.5], ("t",))


def test_preserve_all_gives_pointwise_scores():
    result = percent_within_x(_da([0, 3, np.nan]), _da([0.5, 1, 1]), 1, preserve_dims="all")
    # |errors| = 0.5 (hit), 2 (miss), missing
    _check(result, [100, 0, np.nan], ("t",))


def test_default_is_inclusive():
    result = percent_within_x(_da([1, 3]), _da([0, 0]), 1)
    # |errors| = 1, 3; 1 <= 1 -> 1/2
    _check(result, 50)


def test_exclusive_excludes_equality():
    result = percent_within_x(_da([1, 0.5]), _da([0, 0]), 1, is_inclusive=False)
    # 1 < 1 false, 0.5 < 1 true -> 1/2
    _check(result, 50)


def test_error_direction_is_ignored():
    result = percent_within_x(_da([-2, 2, -4, 4]), _da([0, 0, 0, 0]), 2)
    # |errors| = 2, 2, 4, 4 -> 2/4
    _check(result, 50)


def test_nan_pairs_are_excluded_from_numerator_and_denominator():
    fcst = _da([1, np.nan, 5, 2, np.nan])
    obs = _da([1, 1, 1, np.nan, np.nan])
    result = percent_within_x(fcst, obs, 1)
    # valid pairs: errors 0 (hit), 4 (miss) -> 1/2
    _check(result, 50)


def test_no_valid_pairs_gives_nan():
    result = percent_within_x(_da([np.nan, 1]), _da([1, np.nan]), 1)
    # 0 valid pairs -> NaN
    _check(result, np.nan)


def test_nan_handling_per_preserved_slice():
    fcst = _da([[np.nan, np.nan], [0, 9]], ("a", "t"))
    obs = _da([[0, 0], [0, 0]], ("a", "t"))
    result = percent_within_x(fcst, obs, 1, reduce_dims="t")
    # a0: no valid pairs -> NaN; a1: 1/2
    _check(result, [np.nan, 50], ("a",))


@pytest.mark.parametrize(
    "decimals, expected",
    [
        # raw error 0.30000000000000004 > 0.3 -> miss
        (None, 0.0),
        (20, 0.0),
        # rounded error 0.3 <= 0.3 -> hit
        (5, 100.0),
    ],
)
def test_decimals_controls_floating_point(decimals, expected):
    obs = _da([0.1 + 0.2])
    result = percent_within_x(obs + 0.3, obs, 0.3, decimals=decimals)
    _check(result, expected)


def test_decimals_zero_rounds_errors():
    result = percent_within_x(_da([1.4, 1.6]), _da([0, 0]), 1, decimals=0)
    # round(1.4)=1 (hit), round(1.6)=2 (miss) -> 1/2
    _check(result, 50)


def test_decimals_applies_before_exclusive_comparison():
    result = percent_within_x(_da([0.96, 0.5]), _da([0, 0]), 1, decimals=1, is_inclusive=False)
    # round(0.96)=1.0, not < 1; 0.5 < 1 -> 1/2
    _check(result, 50)


def test_angular_wraps_across_north():
    fcst = _da([359, 1, 10, 180])
    obs = _da([1, 359, 350, 0])
    result = percent_within_x(fcst, obs, 5, is_angular=True)
    # angular distances: 2, 2, 20, 180 -> 2/4
    _check(result, 50)


def test_non_angular_does_not_wrap():
    result = percent_within_x(_da([359]), _da([1]), 5)
    # |359 - 1| = 358 > 5 -> 0
    _check(result, 0)


def test_angular_opposite_directions():
    result = percent_within_x(_da([270, 0]), _da([90, 181]), 179, is_angular=True)
    # distances: 180 (miss), 360 - 181 = 179 (hit) -> 1/2
    _check(result, 50)


def test_broadcasting_scalar_like_obs():
    fcst = _da([[1, 2], [3, 4]], ("a", "t"))
    obs = _da([1, 4])  # dim t
    result = percent_within_x(fcst, obs, 1, reduce_dims="a")
    # t0: |1-1|=0, |3-1|=2 -> 50; t1: |2-4|=2, |4-4|=0 -> 50
    _check(result, [50, 50], ("t",))


def test_dataset_inputs_are_scored_per_variable():
    fcst = xr.Dataset({"u": _da([0, 2]), "v": _da([0, 0])})
    obs = xr.Dataset({"u": _da([0, 0]), "v": _da([0, 0])})
    result = percent_within_x(fcst, obs, 1)
    # u: 1/2; v: 2/2
    _check(result["u"], 50)
    _check(result["v"], 100)


def test_inputs_are_not_modified():
    fcst = _da([359, np.nan])
    obs = _da([1, 2])
    fcst_before, obs_before = fcst.copy(deep=True), obs.copy(deep=True)
    percent_within_x(fcst, obs, 5, is_angular=True, decimals=1)
    xr.testing.assert_identical(fcst, fcst_before)
    xr.testing.assert_identical(obs, obs_before)


def test_both_reduce_and_preserve_dims_raises():
    with pytest.raises(Exception):
        percent_within_x(_da([1]), _da([1]), 1, reduce_dims="t", preserve_dims="t")


# LOOKS WRONG: the description says values are compared with the threshold "(plus an optional tolerance)", but I would expect no mention of a tolerance, because the signature and equations have only `threshold`.
# LOOKS WRONG: the summary says it computes the "proportion" of forecasts, but I would expect "percentage", because the equations multiply by 100 and the range is [0, 100].
