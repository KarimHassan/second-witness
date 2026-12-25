import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import percent_within_x


def da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def example_data():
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


def test_inclusive_counts_error_equal_to_threshold():
    # errors: 0, 1, 2, 3
    result = percent_within_x(da([0, 1, 2, 3]), da([0, 0, 0, 0]), 2)
    # <= 2: 3 of 4 -> 100 * 3 / 4 = 75
    np.testing.assert_allclose(result.values, 75.0)


def test_exclusive_omits_error_equal_to_threshold():
    result = percent_within_x(da([0, 1, 2, 3]), da([0, 0, 0, 0]), 2, is_inclusive=False)
    # < 2: 2 of 4 -> 50
    np.testing.assert_allclose(result.values, 50.0)


def test_error_direction_does_not_matter():
    # absolute errors: |-1|=1, |1|=1, |-5|=5, |5|=5
    result = percent_within_x(da([9, 11, 5, 15]), da([10, 10, 10, 10]), 1)
    # 2 of 4 -> 50
    np.testing.assert_allclose(result.values, 50.0)


@pytest.mark.parametrize(
    "threshold, expected",
    [
        (0.5, 0.0),  # errors 1, 2, 3: 0 of 3 -> 0
        (1.5, 100.0 / 3),  # 1 of 3
        (2.5, 200.0 / 3),  # 2 of 3
        (3.5, 100.0),  # 3 of 3
    ],
)
def test_range_of_thresholds(threshold, expected):
    result = percent_within_x(da([1, 2, 3]), da([0, 0, 0]), threshold)
    np.testing.assert_allclose(result.values, expected)


def test_nan_pairs_excluded_from_numerator_and_denominator():
    fcst = da([1, np.nan, 3, 10, np.nan])
    obs = da([1, 2, np.nan, 0, np.nan])
    # valid pairs: errors 0 and 10; 1 of 2 within 1 -> 50
    result = percent_within_x(fcst, obs, 1)
    np.testing.assert_allclose(result.values, 50.0)


def test_no_valid_pairs_gives_nan():
    result = percent_within_x(da([np.nan, 1]), da([1, np.nan]), 1)
    assert np.isnan(result.values)


def test_nan_handled_separately_for_each_preserved_slice():
    fcst = da([[0, np.nan, 5], [np.nan, np.nan, np.nan]], dims=("x", "t"))
    obs = da([[0, 0, 0], [0, 0, 0]], dims=("x", "t"))
    result = percent_within_x(fcst, obs, 1, preserve_dims=["x"])
    # x=0: errors 0, 5 -> 1 of 2 = 50; x=1: no valid pairs -> NaN
    np.testing.assert_allclose(result.values, [50.0, np.nan])


def test_example_reduce_t():
    fcst, obs = example_data()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["t"])
    # error = |0.2*obs + 0.1| <= 0.5 when -3 <= obs <= 2; count out of 3
    expected = 100 * np.array([[2, 0], [2, 0], [1, 2], [1, 1]]) / 3
    np.testing.assert_allclose(result.transpose("x", "y").values, expected)


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        # counts of obs <= 2 per t: 2, 6, 1 out of 8
        (True, [25.0, 75.0, 12.5]),
        # obs == 2 (error 0.5) removed: 1, 1, 1 out of 8
        (False, [12.5, 12.5, 12.5]),
    ],
)
def test_example_reduce_x_y(inclusive, expected):
    fcst, obs = example_data()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["x", "y"], is_inclusive=inclusive)
    assert result.dims == ("t",)
    np.testing.assert_allclose(result.values, expected)


def test_default_reduces_all_dimensions():
    fcst, obs = example_data()
    result = percent_within_x(fcst, obs, 0.5)
    # 2 + 6 + 1 = 9 of 24 -> 37.5
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 37.5)


def test_preserve_dims_matches_equivalent_reduction():
    fcst, obs = example_data()
    result = percent_within_x(fcst, obs, 0.5, preserve_dims=["t"])
    # counts 2, 6, 1 out of 8
    assert result.dims == ("t",)
    np.testing.assert_allclose(result.values, [25.0, 75.0, 12.5])


def test_reduce_and_preserve_together_raises():
    with pytest.raises(ValueError):
        percent_within_x(da([1]), da([1]), 1, reduce_dims=["t"], preserve_dims=["t"])


def test_angular_wraps_across_north():
    # angular distances: 20, 20, 2, 90
    fcst = da([350, 10, 359, 90])
    obs = da([10, 350, 1, 0])
    result = percent_within_x(fcst, obs, 25, is_angular=True)
    # 3 of 4 -> 75
    np.testing.assert_allclose(result.values, 75.0)


def test_non_angular_does_not_wrap():
    # linear errors: 340, 340
    result = percent_within_x(da([350, 10]), da([10, 350]), 25)
    # 0 of 2 -> 0
    np.testing.assert_allclose(result.values, 0.0)


def test_angular_exclusive_boundary():
    # angular distances: 20, 10
    fcst = da([350, 5])
    obs = da([10, 355])
    inclusive = percent_within_x(fcst, obs, 20, is_angular=True)
    exclusive = percent_within_x(fcst, obs, 20, is_angular=True, is_inclusive=False)
    # <= 20: 2 of 2 = 100; < 20: 1 of 2 = 50
    np.testing.assert_allclose(inclusive.values, 100.0)
    np.testing.assert_allclose(exclusive.values, 50.0)


def test_no_rounding_by_default():
    obs = da([0.1 + 0.2])
    fcst = obs + 0.3
    # error 0.30000000000000004 > 0.3 -> 0 of 1
    result = percent_within_x(fcst, obs, 0.3)
    np.testing.assert_allclose(result.values, 0.0)


def test_decimals_rounds_error_before_inclusive_comparison():
    obs = da([0.1 + 0.2])
    fcst = obs + 0.3
    # round(0.30000000000000004, 5) = 0.3 <= 0.3 -> 100
    result = percent_within_x(fcst, obs, 0.3, decimals=5)
    np.testing.assert_allclose(result.values, 100.0)


def test_decimals_rounds_error_before_exclusive_comparison():
    # error 0.96 rounds to 1.0 at 1 decimal; 1.0 < 1 is false
    result = percent_within_x(da([0.96]), da([0.0]), 1, decimals=1, is_inclusive=False)
    np.testing.assert_allclose(result.values, 0.0)


def test_decimals_zero_is_applied():
    # errors 1.4 -> 1, 1.6 -> 2; <= 1: 1 of 2 -> 50
    result = percent_within_x(da([1.4, 1.6]), da([0, 0]), 1, decimals=0)
    np.testing.assert_allclose(result.values, 50.0)


def test_dataset_inputs_scored_per_variable():
    fcst = xr.Dataset({"a": da([0, 2]), "b": da([0, 0])})
    obs = xr.Dataset({"a": da([0, 0]), "b": da([0, 0])})
    result = percent_within_x(fcst, obs, 1)
    # a: 1 of 2 = 50; b: 2 of 2 = 100
    np.testing.assert_allclose(result["a"].values, 50.0)
    np.testing.assert_allclose(result["b"].values, 100.0)


# LOOKS WRONG: the description says "within a specified threshold (plus an optional tolerance)", but I would expect only the threshold, since neither the signature nor the equations have a tolerance parameter.
