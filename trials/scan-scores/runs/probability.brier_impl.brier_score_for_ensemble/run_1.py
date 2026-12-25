import operator

import numpy as np
import pytest
import xarray as xr

from scores.probability.brier_impl import brier_score_for_ensemble

STATIONS = ["A", "B", "C"]


def _fcst():
    return xr.DataArray(
        [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 1.0], [6.0, 7.0, 8.0, 2.0]],
        dims=["station", "member"],
        coords={"station": STATIONS, "member": [0, 1, 2, 3]},
    )


def _obs():
    return xr.DataArray([3.0, 0.0, 1.0], dims=["station"], coords={"station": STATIONS})


def _score(fcst=None, obs=None, thresholds=2.0, **kwargs):
    fcst = _fcst() if fcst is None else fcst
    obs = _obs() if obs is None else obs
    return brier_score_for_ensemble(fcst, obs, "member", thresholds, **kwargs)


def _check(result, expected, dims):
    assert set(result.dims) == set(dims)
    np.testing.assert_allclose(result.transpose(*dims).values, expected, rtol=1e-12, atol=1e-12)


def _two_lead_data():
    # lead 0 is the base data; in lead 1 no member forecasts the event but it is always observed
    fcst = xr.concat([_fcst(), xr.zeros_like(_fcst())], dim="lead").assign_coords(lead=[0, 1])
    obs = xr.concat([_obs(), xr.full_like(_obs(), 3.0)], dim="lead").assign_coords(lead=[0, 1])
    return fcst, obs


def test_fair_score_at_each_point():
    result = _score(preserve_dims="all")
    expected = [
        [0.0],  # A: i=3, y=1: (3/4-1)^2 - 3*1/(16*3) = 1/16 - 1/16
        [0.0],  # B: i=1, y=0: (1/4)^2 - 1*3/(16*3) = 1/16 - 1/16
        [1.0],  # C: i=4, y=0: 1 - 4*0/(16*3)
    ]
    _check(result, expected, ["station", "threshold"])


def test_unfair_score_at_each_point():
    result = _score(preserve_dims="all", fair_correction=False)
    expected = [
        [1 / 16],  # A: (3/4-1)^2
        [1 / 16],  # B: (1/4-0)^2
        [1.0],  # C: (4/4-0)^2
    ]
    _check(result, expected, ["station", "threshold"])


@pytest.mark.parametrize(
    "fair, expected",
    [
        # threshold 2: (0+0+1)/3; threshold 5: A i=0 y=0 -> 0, B i=1 y=0 -> 0,
        # C i=3 y=0 -> 9/16 - 3/48 = 1/2, mean 1/6
        (True, [1 / 3, 1 / 6]),
        # threshold 2: (1/16+1/16+1)/3 = 3/8; threshold 5: (0+1/16+9/16)/3 = 5/24
        (False, [3 / 8, 5 / 24]),
    ],
)
def test_multiple_thresholds_mean_over_all_dims(fair, expected):
    result = _score(thresholds=[2.0, 5.0], fair_correction=fair)
    _check(result, expected, ["threshold"])
    np.testing.assert_array_equal(result["threshold"].values, [2.0, 5.0])


@pytest.mark.parametrize("event_operator", [operator.gt, operator.le])
@pytest.mark.parametrize(
    "fair, expected",
    [
        # A: i=2, y=1: 1/4 - 4/48 = 1/6; B: i=1, y=0: 0; C: i=3, y=0: 9/16 - 3/48 = 1/2
        (True, [[1 / 6], [0.0], [1 / 2]]),
        # A: (2/4-1)^2; B: (1/4)^2; C: (3/4)^2
        (False, [[1 / 4], [1 / 16], [9 / 16]]),
    ],
)
def test_strict_operator_and_its_complement(event_operator, fair, expected):
    result = _score(preserve_dims="all", event_threshold_operator=event_operator, fair_correction=fair)
    _check(result, expected, ["station", "threshold"])


def test_lt_matches_ge():
    result = _score(preserve_dims="all", event_threshold_operator=operator.lt)
    # same values as for ge: A 0, B 0, C 1
    _check(result, [[0.0], [0.0], [1.0]], ["station", "threshold"])


@pytest.mark.parametrize("fair", [True, False])
def test_single_member_has_no_correction(fair):
    fcst = xr.DataArray([[3.0], [3.0], [0.0]], dims=["station", "member"], coords={"station": STATIONS})
    result = _score(fcst=fcst, preserve_dims="all", fair_correction=fair)
    # A: (1-1)^2 = 0; B: (1-0)^2 = 1; C: (0-0)^2 = 0
    _check(result, [[0.0], [1.0], [0.0]], ["station", "threshold"])


def test_two_members_fair_correction():
    fcst = xr.DataArray([[3.0, 0.0], [3.0, 0.0]], dims=["station", "member"], coords={"station": ["A", "B"]})
    obs = xr.DataArray([3.0, 0.0], dims=["station"], coords={"station": ["A", "B"]})
    result = _score(fcst=fcst, obs=obs, preserve_dims="all")
    # i=1, m=2: (1/2-y)^2 - 1*1/(4*1) = 1/4 - 1/4 for y=0 and y=1
    _check(result, [[0.0], [0.0]], ["station", "threshold"])


def test_reduce_dims():
    fcst, obs = _two_lead_data()
    result = _score(fcst=fcst, obs=obs, reduce_dims="station")
    # lead 0: (0+0+1)/3; lead 1: i=0, y=1 at every station -> 1
    _check(result, [[1 / 3], [1.0]], ["lead", "threshold"])


def test_preserve_dims():
    fcst, obs = _two_lead_data()
    result = _score(fcst=fcst, obs=obs, preserve_dims="station")
    # A: (0+1)/2; B: (0+1)/2; C: (1+1)/2
    _check(result, [[0.5], [0.5], [1.0]], ["station", "threshold"])


@pytest.mark.parametrize(
    "fair, expected",
    [
        (True, [0.5]),  # (1*0 + 2*0 + 3*1)/6
        (False, [17 / 32]),  # (1/16 + 2/16 + 3)/6 = (51/16)/6
    ],
)
def test_weighted_mean(fair, expected):
    weights = xr.DataArray([1.0, 2.0, 3.0], dims=["station"], coords={"station": STATIONS})
    result = _score(weights=weights, fair_correction=fair)
    _check(result, expected, ["threshold"])


def test_custom_threshold_dim_name():
    result = _score(threshold_dim="level")
    # (0+0+1)/3
    _check(result, [1 / 3], ["level"])


def test_dataset_input():
    result = _score(fcst=_fcst().to_dataset(name="x"), obs=_obs().to_dataset(name="x"))
    # (0+0+1)/3
    _check(result["x"], [1 / 3], ["threshold"])


@pytest.mark.parametrize(
    "fair, expected",
    [
        # t1: i=2, y=0: 4/9 - 2/18 = 1/3; t2: i=2, y=1: 1/9 - 2/18 = 0; mean 1/6
        # t1 at 0.5: i=1, y=0: 1/9 - 2/18 = 0; t2: i=0, y=1: 1; mean 1/2
        (True, [1 / 6, 1 / 2]),
        # 0.1: (4/9 + 1/9)/2 = 5/18; 0.5: (1/9 + 1)/2 = 5/9
        (False, [5 / 18, 5 / 9]),
    ],
)
def test_documented_example(fair, expected):
    fcst = xr.DataArray([[0.1, 4.2, 0.0], [0.4, -1.2, 0.3]], dims=["time", "member"], coords={"time": [1, 2]})
    obs = xr.DataArray([0, 1], dims=["time"], coords={"time": [1, 2]})
    result = _score(fcst=fcst, obs=obs, thresholds=[0.1, 0.5], fair_correction=fair)
    _check(result, expected, ["threshold"])


def test_decreasing_thresholds_raise():
    with pytest.raises(ValueError):
        _score(thresholds=[5.0, 2.0])


def test_threshold_dim_in_fcst_raises():
    with pytest.raises(ValueError):
        _score(threshold_dim="station", obs=xr.DataArray(3.0))


def test_threshold_dim_in_obs_raises():
    obs = _obs().expand_dims(threshold=[1])
    with pytest.raises(ValueError):
        _score(obs=obs)


def test_threshold_dim_in_weights_raises():
    weights = xr.DataArray([1.0], dims=["threshold"], coords={"threshold": [2.0]})
    with pytest.raises(ValueError):
        _score(weights=weights)


def test_missing_ensemble_dim_raises():
    with pytest.raises(ValueError):
        brier_score_for_ensemble(_fcst(), _obs(), "not_a_dim", 2.0)


# LOOKS WRONG: preserve_dims='all' is said to give "the absolute error at each point" in the shape of the forecast, with forecast and observed dimensions matching precisely; I would expect the Brier score per point, without the ensemble dimension and with a threshold dimension, since obs has no ensemble dimension and the documented score is a squared error with an optional correction.

# NOT SETTLED: NaN ensemble members: should they be dropped, so that m and i count only valid members at each coordinate, or should the score at that coordinate be NaN?
# NOT SETTLED: NaN observations: should the score at that point be NaN (and skipped in means), or should the comparison count as a non-event (y=0)?
