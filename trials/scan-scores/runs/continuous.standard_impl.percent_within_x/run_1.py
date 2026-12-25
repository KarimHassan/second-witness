import numpy as np
import pytest
import xarray as xr

from scores.continuous.standard_impl import percent_within_x


def _da(values, dims=("t",)):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims))


def _docs_pair():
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


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        # errors 0, 1, 2, 3; <= 2 gives 3 of 4 = 75
        (True, 75.0),
        # < 2 gives 2 of 4 = 50
        (False, 50.0),
    ],
)
def test_inclusive_and_exclusive(inclusive, expected):
    result = percent_within_x(_da([0, 1, 2, 3]), _da([0, 0, 0, 0]), 2, is_inclusive=inclusive)
    np.testing.assert_allclose(result.values, expected)


def test_default_is_inclusive():
    # errors 1, 2; <= 1 gives 1 of 2 = 50
    result = percent_within_x(_da([1, 2]), _da([0, 0]), 1)
    np.testing.assert_allclose(result.values, 50.0)


def test_error_sign_is_ignored():
    # |-1| = 1, |1| = 1, |-3| = 3, |3| = 3; <= 1 gives 2 of 4 = 50
    result = percent_within_x(_da([-1, 1, -3, 3]), _da([0, 0, 0, 0]), 1)
    np.testing.assert_allclose(result.values, 50.0)


@pytest.mark.parametrize(
    "threshold, expected",
    [
        # no error (5, 6) is <= 1: 0 of 2 = 0
        (1, 0.0),
        # both errors are <= 10: 2 of 2 = 100
        (10, 100.0),
    ],
)
def test_bounds(threshold, expected):
    result = percent_within_x(_da([5, 6]), _da([0, 0]), threshold)
    np.testing.assert_allclose(result.values, expected)


def test_nans_in_either_input_are_excluded():
    fcst = _da([np.nan, 1, 1, 5, np.nan])
    obs = _da([1, np.nan, 1, 1, np.nan])
    # valid pairs are indices 2 and 3 with errors 0 and 4; 1 of 2 = 50
    result = percent_within_x(fcst, obs, 1)
    np.testing.assert_allclose(result.values, 50.0)


def test_no_valid_pairs_gives_nan():
    # 0 valid pairs, documented as NaN
    result = percent_within_x(_da([np.nan, 1]), _da([1, np.nan]), 1)
    assert np.isnan(result.values)


def test_nan_handling_per_preserved_element():
    fcst = _da([[0, np.nan, 5], [np.nan, np.nan, np.nan]], dims=("x", "t"))
    obs = _da([[0, 0, 0], [0, 0, 0]], dims=("x", "t"))
    result = percent_within_x(fcst, obs, 1, preserve_dims=["x"])
    # x=0: valid errors 0, 5 -> 1 of 2 = 50; x=1: no valid pairs -> NaN
    np.testing.assert_allclose(result.values, [50.0, np.nan])


def test_docs_reduce_t():
    fcst, obs = _docs_pair()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["t"])
    # errors are |0.2*obs + 0.1|, so <= 0.5 holds for obs in {-1, 1, 2}
    # counts out of 3 per (x, y): [2, 0], [2, 0], [1, 2], [1, 1]
    expected = 100 * np.array([[2, 0], [2, 0], [1, 2], [1, 1]]) / 3
    np.testing.assert_allclose(result.transpose("x", "y").values, expected)


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        # counts out of 8 per t: 2, 6, 1
        (True, [25.0, 75.0, 12.5]),
        # obs=2 (error 0.5) drops out: 1, 1, 1 out of 8
        (False, [12.5, 12.5, 12.5]),
    ],
)
def test_docs_reduce_space(inclusive, expected):
    fcst, obs = _docs_pair()
    result = percent_within_x(fcst, obs, 0.5, reduce_dims=["x", "y"], is_inclusive=inclusive)
    assert result.dims == ("t",)
    np.testing.assert_allclose(result.values, expected)


def test_preserve_dims():
    fcst, obs = _docs_pair()
    result = percent_within_x(fcst, obs, 0.5, preserve_dims=["t"])
    assert result.dims == ("t",)
    # counts out of 8 per t: 2, 6, 1
    np.testing.assert_allclose(result.values, [25.0, 75.0, 12.5])


def test_default_reduces_all_dims():
    fcst, obs = _docs_pair()
    result = percent_within_x(fcst, obs, 0.5)
    assert result.dims == ()
    # (2 + 6 + 1) of 24 = 37.5
    np.testing.assert_allclose(result.values, 37.5)


def test_both_reduce_and_preserve_raises():
    fcst, obs = _docs_pair()
    with pytest.raises(Exception):
        percent_within_x(fcst, obs, 0.5, reduce_dims=["t"], preserve_dims=["x"])


def test_broadcasting():
    fcst = _da([[0, 1], [2, 3]], dims=("m", "t"))
    obs = _da([0, 1])
    result = percent_within_x(fcst, obs, 0.5, preserve_dims=["m"])
    # m=0: errors 0, 0 -> 100; m=1: errors 2, 2 -> 0
    np.testing.assert_allclose(result.values, [100.0, 0.0])


def test_dataset_input():
    fcst = xr.Dataset({"a": _da([0, 2]), "b": _da([0, 0])})
    obs = xr.Dataset({"a": _da([0, 0]), "b": _da([0, 0])})
    result = percent_within_x(fcst, obs, 1)
    # a: errors 0, 2 -> 50; b: errors 0, 0 -> 100
    np.testing.assert_allclose(result["a"].values, 50.0)
    np.testing.assert_allclose(result["b"].values, 100.0)


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        # circular distances 2, 20, 180, 10; <= 10 gives 2 of 4 = 50
        (True, 50.0),
        # < 10 gives 1 of 4 = 25
        (False, 25.0),
    ],
)
def test_angular(inclusive, expected):
    result = percent_within_x(
        _da([359, 10, 180, 90]),
        _da([1, 350, 0, 100]),
        10,
        is_angular=True,
        is_inclusive=inclusive,
    )
    np.testing.assert_allclose(result.values, expected)


def test_non_angular_does_not_wrap():
    # absolute errors 358, 340, 180, 10; <= 10 gives 1 of 4 = 25
    result = percent_within_x(_da([359, 10, 180, 90]), _da([1, 350, 0, 100]), 10)
    np.testing.assert_allclose(result.values, 25.0)


@pytest.mark.parametrize(
    "decimals, inclusive, expected",
    [
        # error 0.52 is not <= 0.5
        (None, True, 0.0),
        # round(0.52, 1) = 0.5 <= 0.5
        (1, True, 100.0),
        # round(0.52, 1) = 0.5 is not < 0.5
        (1, False, 0.0),
        # round(0.52, 2) = 0.52 is not <= 0.5
        (2, True, 0.0),
    ],
)
def test_decimals_rounds_the_error(decimals, inclusive, expected):
    result = percent_within_x(_da([1.26]), _da([0.74]), 0.5, decimals=decimals, is_inclusive=inclusive)
    np.testing.assert_allclose(result.values, expected)


def test_docs_floating_point_example():
    obs = _da([0.1 + 0.2])
    fcst = obs + 0.3
    # unrounded error is 0.30000000000000004 > 0.3 -> 0
    np.testing.assert_allclose(percent_within_x(fcst, obs, 0.3, decimals=20).values, 0.0)
    # round(error, 5) = 0.3 <= 0.3 -> 100
    np.testing.assert_allclose(percent_within_x(fcst, obs, 0.3, decimals=5).values, 100.0)


# LOOKS WRONG: the description says values are within the threshold "(plus an optional tolerance)", but I would expect no mention of one, since neither the signature nor the equations have a tolerance parameter.
