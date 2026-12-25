import operator

import numpy as np
import pytest
import xarray as xr

from scores.probability.brier_impl import brier_score_for_ensemble


def _example_data():
    fcst = xr.DataArray(
        [[0.1, 4.2, 0.0], [0.4, -1.2, 0.3]],
        coords={"time": [1, 2], "ensemble": ["A", "B", "C"]},
        dims=["time", "ensemble"],
    )
    obs = xr.DataArray([0, 1], coords={"time": [1, 2]}, dims=["time"])
    return fcst, obs


def _grid_data():
    # Members per point, threshold 1:
    #   (x=0, t=0): [0, 0, 2, 2] -> i=2, obs 2 -> y=1
    #   (x=0, t=1): [2, 2, 2, 0] -> i=3, obs 0 -> y=0
    #   (x=1, t=0): [0, 0, 0, 0] -> i=0, obs 2 -> y=1
    #   (x=1, t=1): [2, 0, 0, 0] -> i=1, obs 2 -> y=1
    fcst = xr.DataArray(
        [[[0, 0, 2, 2], [2, 2, 2, 0]], [[0, 0, 0, 0], [2, 0, 0, 0]]],
        coords={"x": [0, 1], "t": [0, 1], "member": [0, 1, 2, 3]},
        dims=["x", "t", "member"],
    )
    obs = xr.DataArray([[2, 0], [2, 2]], coords={"x": [0, 1], "t": [0, 1]}, dims=["x", "t"])
    return fcst, obs


# Fair scores with m=4, so the correction is i(4-i)/(16*3):
#   (0,0): (2/4-1)^2 - 4/48 = 1/4 - 1/12 = 1/6
#   (0,1): (3/4-0)^2 - 3/48 = 9/16 - 1/16 = 1/2
#   (1,0): (0-1)^2 - 0 = 1
#   (1,1): (1/4-1)^2 - 3/48 = 9/16 - 1/16 = 1/2
FAIR = np.array([[1 / 6, 1 / 2], [1.0, 1 / 2]])

# Uncorrected scores: (i/4 - y)^2
#   (0,0): 1/4; (0,1): 9/16; (1,0): 1; (1,1): 9/16
UNFAIR = np.array([[1 / 4, 9 / 16], [1.0, 9 / 16]])


def test_documented_example_single_threshold():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5)
    # t1: i=1, y=0: 1/9 - 2/18 = 0; t2: i=0, y=1: 1; mean = 1/2
    assert result.dims == ("threshold",)
    np.testing.assert_allclose(result.values, [0.5])


def test_documented_example_multiple_thresholds():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", [0.1, 0.5])
    # threshold 0.1: t1: i=2, y=0: 4/9 - 2/18 = 1/3; t2: i=2, y=1: 1/9 - 2/18 = 0; mean = 1/6
    # threshold 0.5: 1/2 (see single-threshold test)
    np.testing.assert_allclose(result.values, [1 / 6, 1 / 2])


@pytest.mark.parametrize("fair, expected", [(True, FAIR), (False, UNFAIR)])
def test_pointwise_scores_preserve_all(fair, expected):
    fcst, obs = _grid_data()
    result = brier_score_for_ensemble(fcst, obs, "member", 1, preserve_dims="all", fair_correction=fair)
    assert set(result.dims) == {"x", "t", "threshold"}
    actual = result.isel(threshold=0).transpose("x", "t").values
    np.testing.assert_allclose(actual, expected)


def test_default_is_fair_and_reduces_all_dims():
    fcst, obs = _grid_data()
    result = brier_score_for_ensemble(fcst, obs, "member", 1)
    # (1/6 + 1/2 + 1 + 1/2) / 4 = 13/24
    assert result.dims == ("threshold",)
    np.testing.assert_allclose(result.values, [13 / 24])


def test_uncorrected_mean():
    fcst, obs = _grid_data()
    result = brier_score_for_ensemble(fcst, obs, "member", 1, fair_correction=False)
    # (4/16 + 9/16 + 16/16 + 9/16) / 4 = 38/64
    np.testing.assert_allclose(result.values, [38 / 64])


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "t"}, {"preserve_dims": "x"}])
def test_partial_reduction_over_t(kwargs):
    fcst, obs = _grid_data()
    result = brier_score_for_ensemble(fcst, obs, "member", 1, **kwargs)
    assert set(result.dims) == {"x", "threshold"}
    # x=0: (1/6 + 1/2)/2 = 1/3; x=1: (1 + 1/2)/2 = 3/4
    np.testing.assert_allclose(result.isel(threshold=0).values, [1 / 3, 3 / 4])


def test_weighted_mean():
    fcst, obs = _grid_data()
    weights = xr.DataArray([1.0, 3.0], coords={"x": [0, 1]}, dims=["x"])
    result = brier_score_for_ensemble(fcst, obs, "member", 1, weights=weights)
    # weighted mean: (1*(1/6 + 1/2) + 3*(1 + 1/2)) / (2*1 + 2*3) = (2/3 + 9/2)/8 = 31/48
    np.testing.assert_allclose(result.values, [31 / 48])


@pytest.mark.parametrize(
    "op, expected",
    [
        # fcst [0, 1, 2], obs 1, threshold 1
        # ge: i=2, y=1: (2/3-1)^2 - 2/18 = 1/9 - 1/9 = 0
        (operator.ge, 0.0),
        # lt: complement of ge: i=1, y=0: 1/9 - 2/18 = 0
        (operator.lt, 0.0),
        # gt: i=1, y=0: 1/9 - 2/18 = 0
        (operator.gt, 0.0),
        # le: complement of gt: i=2, y=1: 1/9 - 2/18 = 0
        (operator.le, 0.0),
    ],
)
def test_operators_fair_at_threshold(op, expected):
    fcst = xr.DataArray([0, 1, 2], dims=["member"])
    obs = xr.DataArray(1)
    result = brier_score_for_ensemble(fcst, obs, "member", 1, event_threshold_operator=op)
    np.testing.assert_allclose(result.values, [expected], atol=1e-12)


@pytest.mark.parametrize(
    "op, expected",
    [
        # fcst [0, 1, 1, 2], obs 1, threshold 1
        # ge: i=3, y=1: (3/4-1)^2 = 1/16
        (operator.ge, 1 / 16),
        # lt: i=1, y=0: (1/4)^2 = 1/16
        (operator.lt, 1 / 16),
        # gt: i=1, y=0: (1/4)^2 = 1/16
        (operator.gt, 1 / 16),
        # le: i=3, y=1: (3/4-1)^2 = 1/16
        (operator.le, 1 / 16),
    ],
)
def test_operators_uncorrected_at_threshold(op, expected):
    fcst = xr.DataArray([0, 1, 1, 2], dims=["member"])
    obs = xr.DataArray(1)
    result = brier_score_for_ensemble(
        fcst, obs, "member", 1, event_threshold_operator=op, fair_correction=False
    )
    np.testing.assert_allclose(result.values, [expected])


def test_ge_and_gt_differ_when_obs_equals_threshold():
    fcst = xr.DataArray([2, 2, 2, 1], dims=["member"])
    obs = xr.DataArray(1)
    ge = brier_score_for_ensemble(fcst, obs, "member", 1, fair_correction=False)
    gt = brier_score_for_ensemble(
        fcst, obs, "member", 1, fair_correction=False, event_threshold_operator=operator.gt
    )
    # ge: i=4, y=1: (1-1)^2 = 0
    np.testing.assert_allclose(ge.values, [0.0])
    # gt: i=3, y=0: (3/4)^2 = 9/16
    np.testing.assert_allclose(gt.values, [9 / 16])


def test_single_member_has_no_correction():
    fcst = xr.DataArray([[2], [2]], dims=["t", "member"])
    obs = xr.DataArray([2, 0], dims=["t"])
    result = brier_score_for_ensemble(fcst, obs, "member", 1, preserve_dims="all")
    # t0: (1-1)^2 = 0; t1: (1-0)^2 = 1
    np.testing.assert_allclose(result.isel(threshold=0).values, [0.0, 1.0])


def test_custom_threshold_dim_name():
    fcst, obs = _grid_data()
    result = brier_score_for_ensemble(fcst, obs, "member", [1, 3], threshold_dim="level")
    assert result.dims == ("level",)
    # level 1: 13/24; level 3: no member or obs reaches 3, so every score is 0
    np.testing.assert_allclose(result.values, [13 / 24, 0.0], atol=1e-12)


def test_decreasing_thresholds_raise():
    fcst, obs = _grid_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs, "member", [2, 1])


def test_missing_ensemble_dim_raises():
    fcst, obs = _grid_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs, "not_a_dim", 1)


@pytest.mark.parametrize("bad_input", ["fcst", "obs", "weights"])
def test_threshold_dim_in_input_raises(bad_input):
    fcst, obs = _grid_data()
    inputs = {"fcst": fcst, "obs": obs, "weights": xr.ones_like(obs, dtype=float)}
    inputs[bad_input] = inputs[bad_input].expand_dims("threshold")
    with pytest.raises(ValueError):
        brier_score_for_ensemble(
            inputs["fcst"], inputs["obs"], "member", 1, weights=inputs["weights"]
        )


# LOOKS WRONG: preserve_dims="all" is said to give "the absolute error at each point", I would expect the (fair) Brier score at each point, because the documented equation is a squared probability error with an optional correction.
# LOOKS WRONG: preserve_dims="all" is said to give a result shaped like the forecast, I would expect the forecast dimensions without the ensemble member dimension plus the threshold dimension, because members are aggregated into i/m.

# NOT SETTLED: missing (NaN) ensemble members, should m and i count only the non-missing members at each point, or should that point's score be NaN?
