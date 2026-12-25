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


def _single_case(members, observation):
    fcst = xr.DataArray(members, dims=["ensemble"], coords={"ensemble": np.arange(len(members))})
    obs = xr.DataArray(observation)
    return fcst, obs


def test_fair_score_single_threshold():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5)
    assert result.dims == ("threshold",)
    # t=1: i=1, m=3, y=0: 1/9 - (1*2)/(9*2) = 0
    # t=2: i=0, m=3, y=1: 1 - 0 = 1
    # mean = 0.5
    np.testing.assert_allclose(result.values, [0.5])


def test_fair_score_multiple_thresholds():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", [0.1, 0.5])
    assert result.dims == ("threshold",)
    # threshold 0.1:
    #   t=1: i=2, y=0: 4/9 - 2/18 = 1/3
    #   t=2: i=2, y=1: 1/9 - 2/18 = 0
    #   mean = 1/6
    # threshold 0.5: 0.5
    np.testing.assert_allclose(result.values, [1 / 6, 0.5])


def test_uncorrected_score():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", [0.1, 0.5], fair_correction=False)
    # threshold 0.1: (4/9 + 1/9) / 2 = 5/18
    # threshold 0.5: (1/9 + 1) / 2 = 5/9
    np.testing.assert_allclose(result.values, [5 / 18, 5 / 9])


@pytest.mark.parametrize(
    "number_forecasting, observation, expected",
    [
        # (i/4 - y)^2 - i(4-i)/(16*3)
        (0, 0, 0.0),  # 0 - 0
        (1, 0, 0.0),  # 1/16 - 3/48
        (2, 0, 1 / 6),  # 1/4 - 4/48
        (3, 0, 0.5),  # 9/16 - 3/48
        (4, 0, 1.0),  # 1 - 0
        (0, 1, 1.0),  # 1 - 0
        (1, 1, 0.5),  # 9/16 - 3/48
        (2, 1, 1 / 6),  # 1/4 - 4/48
        (3, 1, 0.0),  # 1/16 - 3/48
        (4, 1, 0.0),  # 0 - 0
    ],
)
def test_fair_score_for_each_member_count(number_forecasting, observation, expected):
    members = [1.0] * number_forecasting + [0.0] * (4 - number_forecasting)
    fcst, obs = _single_case(members, float(observation))
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5)
    np.testing.assert_allclose(result.values, [expected], atol=1e-12)


def test_single_member_gets_no_correction():
    fcst = xr.DataArray([[2.0], [0.0]], dims=["time", "ensemble"])
    obs = xr.DataArray([0.0, 0.0], dims=["time"])
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 1.0)
    # (1 - 0)^2 = 1 and (0 - 0)^2 = 0, mean = 0.5
    np.testing.assert_allclose(result.values, [0.5])


@pytest.mark.parametrize(
    "event_operator, expected",
    [
        # members [2, 2, 3], obs 2, threshold 2, no correction
        (operator.ge, 0.0),  # i=3, y=1: (1 - 1)^2
        (operator.lt, 0.0),  # i=0, y=0: (0 - 0)^2
        (operator.gt, 1 / 9),  # i=1, y=0: (1/3)^2
        (operator.le, 1 / 9),  # i=2, y=1: (2/3 - 1)^2
    ],
)
def test_event_threshold_operator_at_equality(event_operator, expected):
    fcst, obs = _single_case([2.0, 2.0, 3.0], 2.0)
    result = brier_score_for_ensemble(
        fcst, obs, "ensemble", 2.0, fair_correction=False, event_threshold_operator=event_operator
    )
    np.testing.assert_allclose(result.values, [expected], atol=1e-12)


def test_preserve_all_dims():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", [0.1, 0.5], preserve_dims="all")
    assert set(result.dims) == {"time", "threshold"}
    # rows are times, columns are thresholds 0.1 and 0.5
    # t=1: 4/9 - 1/9 = 1/3, 1/9 - 1/9 = 0
    # t=2: 1/9 - 1/9 = 0, 1 - 0 = 1
    np.testing.assert_allclose(
        result.transpose("time", "threshold").values, [[1 / 3, 0.0], [0.0, 1.0]], atol=1e-12
    )


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "station"}, {"preserve_dims": "time"}])
def test_reducing_one_of_two_dims(kwargs):
    fcst = xr.DataArray(
        [[[1.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]],
        dims=["time", "station", "ensemble"],
        coords={"time": [0, 1], "station": [10, 20]},
    )
    obs = xr.DataArray([[1.0, 1.0], [1.0, 0.0]], dims=["time", "station"], coords={"time": [0, 1], "station": [10, 20]})
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5, **kwargs)
    assert set(result.dims) == {"time", "threshold"}
    # m=2, correction = i(2-i)/4
    # time 0: (i=2, y=1) = 0; (i=1, y=1) = 1/4 - 1/4 = 0; mean 0
    # time 1: (i=0, y=1) = 1; (i=2, y=0) = 1; mean 1
    np.testing.assert_allclose(result.transpose("time", "threshold").values, [[0.0], [1.0]], atol=1e-12)


def test_weights():
    fcst, obs = _example_data()
    weights = xr.DataArray([1.0, 3.0], dims=["time"], coords={"time": [1, 2]})
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5, weights=weights)
    # (1*0 + 3*1) / (1 + 3) = 0.75
    np.testing.assert_allclose(result.values, [0.75])


def test_custom_threshold_dim_name():
    fcst, obs = _example_data()
    result = brier_score_for_ensemble(fcst, obs, "ensemble", 0.5, threshold_dim="level")
    assert result.dims == ("level",)
    # same arithmetic as the single threshold case: (0 + 1) / 2
    np.testing.assert_allclose(result.values, [0.5])


def test_decreasing_thresholds_raise():
    fcst, obs = _example_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs, "ensemble", [0.5, 0.1])


def test_threshold_dim_in_fcst_raises():
    fcst, obs = _example_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst.rename({"time": "threshold"}), obs, "ensemble", 0.5)


def test_threshold_dim_in_obs_raises():
    fcst, obs = _example_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs.rename({"time": "threshold"}), "ensemble", 0.5)


def test_threshold_dim_in_weights_raises():
    fcst, obs = _example_data()
    weights = xr.DataArray([1.0, 1.0], dims=["threshold"])
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs, "ensemble", 0.5, weights=weights)


def test_missing_ensemble_dim_raises():
    fcst, obs = _example_data()
    with pytest.raises(ValueError):
        brier_score_for_ensemble(fcst, obs, "member", 0.5)


# LOOKS WRONG: `preserve_dims` says "the errors will be the absolute error at each point", I would expect the per-point Brier score, because the documented equation is a squared probability error (with optional fair correction), not an absolute error.
# LOOKS WRONG: `preserve_dims='all'` says the result has the same shape as the forecast and forecast and observed dimensions must match precisely, I would expect the ensemble dimension to be removed and a threshold dimension added, because the score is computed across members and `obs` has no member dimension in the examples.
# NOT SETTLED: "m is the total number of ensemble members" does not say how NaN members are treated; should m and i count only the non-NaN members at each coordinate, or should any NaN member make that point's score NaN?
