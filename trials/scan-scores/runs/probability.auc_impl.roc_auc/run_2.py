import numpy as np
import pytest
import xarray as xr

from scores.probability.auc_impl import roc_auc


def _da(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["sample"])


def _station_data():
    fcst = xr.DataArray(
        np.array([[0.1, 0.4, 0.35, 0.8], [0.9, 0.8, 0.3, 0.1]]),
        dims=["station", "time"],
        coords={"station": ["a", "b"], "time": [0, 1, 2, 3]},
    )
    obs = xr.DataArray(
        np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=float),
        dims=["station", "time"],
        coords={"station": ["a", "b"], "time": [0, 1, 2, 3]},
    )
    return fcst, obs


@pytest.mark.parametrize(
    "fcst, obs, expected",
    [
        # every event ranks above every non-event: R1=3+4=7, U=7-3=4, 4/4=1
        ([0.9, 0.8, 0.3, 0.1], [1, 1, 0, 0], 1.0),
        # reversed: R1=1+2=3, U=3-3=0, 0/4=0
        ([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0], 0.0),
        # all tied, average rank 2.5: R1=5, U=5-3=2, 2/4=0.5
        ([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0], 0.5),
        # ranks 1,3,2,4: R1=2+4=6, U=6-3=3, 3/4=0.75
        ([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1], 0.75),
        # ranks 1,3,3,3,5: R1=3+3+5=11, U=11-6=5, 5/(3*2)=5/6
        ([0.2, 0.5, 0.5, 0.5, 0.9], [0, 0, 1, 1, 1], 5 / 6),
        # one event at rank 3 of 5: R1=3, U=3-1=2, 2/(1*4)=0.5
        ([0.7, 0.2, 0.6, 0.9, 0.4], [0, 0, 1, 0, 0], 0.5),
        # endpoints of [0, 1]: R1=2, U=2-1=1, 1/1=1
        ([0.0, 1.0], [0, 1], 1.0),
    ],
)
def test_hand_computed_values(fcst, obs, expected):
    result = roc_auc(_da(fcst), _da(obs))
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_matches_pairwise_definition_with_ties(seed):
    rng = np.random.default_rng(seed)
    fcst = rng.integers(0, 11, size=60) / 10
    obs = rng.integers(0, 2, size=60).astype(float)
    obs[0], obs[1] = 0.0, 1.0
    # U/(n1*n0) with average ranks = mean over pairs of (win + 0.5*tie)
    diff = fcst[obs == 1][:, None] - fcst[obs == 0][None, :]
    expected = np.mean((diff > 0) + 0.5 * (diff == 0))
    np.testing.assert_allclose(roc_auc(_da(fcst), _da(obs)).values, expected)


def test_nans_excluded_pairwise():
    fcst = _da([0.1, np.nan, 0.4, 0.35, 0.8, 0.99])
    obs = _da([0, 1, 0, 1, 1, np.nan])
    # remaining pairs are (0.1,0), (0.4,0), (0.35,1), (0.8,1): U=3, 3/4=0.75
    np.testing.assert_allclose(roc_auc(fcst, obs).values, 0.75)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_returns_nan(label):
    result = roc_auc(_da([0.1, 0.5, 0.9]), _da([label] * 3))
    # n1*n0 = 0, documented to return NaN
    assert np.isnan(result.values)


def test_default_reduces_all_dims():
    fcst, obs = _station_data()
    result = roc_auc(fcst, obs)
    assert result.dims == ()
    # events .35,.8,.3,.1 against non-events .1,.4,.9,.8
    # wins plus half ties: 1 + 2.5 + 1 + 0.5 = 5, 5/16 = 0.3125
    np.testing.assert_allclose(result.values, 0.3125)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_dimension_selection(kwargs):
    fcst, obs = _station_data()
    result = roc_auc(fcst, obs, **kwargs)
    assert result.dims == ("station",)
    # a: U=3, 3/4=0.75; b: R1=1+2=3, U=0, 0/4=0
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [0.75, 0.0])


def test_single_class_slice_does_not_affect_other_slices():
    fcst, obs = _station_data()
    obs[1, :] = 1
    result = roc_auc(fcst, obs, preserve_dims="station")
    # a: 3/4=0.75; b has no non-events, so NaN
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [0.75, np.nan])


def test_preserve_all_raises():
    fcst, obs = _station_data()
    with pytest.raises(ValueError):
        roc_auc(fcst, obs, preserve_dims="all")


def test_uniform_weights_match_unweighted():
    fcst = _da([0.1, 0.4, 0.35, 0.8])
    obs = _da([0, 0, 1, 1])
    result = roc_auc(fcst, obs, weights=_da([2.5] * 4))
    # equal weights: same as unweighted, 3/4=0.75
    np.testing.assert_allclose(result.values, 0.75)


def test_zero_weight_excludes_sample():
    fcst = _da([0.1, 0.4, 0.35, 0.8, 0.9])
    obs = _da([0, 0, 1, 1, 0])
    result = roc_auc(fcst, obs, weights=_da([1, 1, 1, 1, 0]))
    # last sample dropped, leaving U=3, 3/4=0.75
    np.testing.assert_allclose(result.values, 0.75)


def test_unequal_weights_keep_perfect_discrimination():
    result = roc_auc(_da([0.9, 0.8, 0.3, 0.1]), _da([1, 1, 0, 0]), weights=_da([1, 7, 2, 5]))
    # every weighted event/non-event pair is a win, so the ratio is 1
    np.testing.assert_allclose(result.values, 1.0)


def test_weights_broadcast_across_dims():
    fcst, obs = _station_data()
    weights = xr.DataArray([2.0, 5.0], dims=["station"], coords={"station": ["a", "b"]})
    result = roc_auc(fcst, obs, preserve_dims="station", weights=weights)
    # weights are constant within each slice: a=0.75, b=0
    np.testing.assert_allclose(result.sel(station=["a", "b"]).values, [0.75, 0.0])


@pytest.mark.parametrize(
    "fcst, obs",
    [
        ([-0.1, 0.5], [0, 1]),
        ([0.5, 1.1], [0, 1]),
        ([0.2, 0.5], [0, 2]),
        ([0.2, 0.5], [0.5, 1]),
    ],
)
def test_invalid_fcst_or_obs_raises(fcst, obs):
    with pytest.raises(ValueError):
        roc_auc(_da(fcst), _da(obs))


@pytest.mark.parametrize("weights", [[1, -1], [1, np.nan], [0, 0]])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        roc_auc(_da([0.2, 0.8]), _da([0, 1]), weights=_da(weights))


def test_check_args_false_gives_same_value_for_valid_input():
    result = roc_auc(_da([0.1, 0.4, 0.35, 0.8]), _da([0, 0, 1, 1]), check_args=False)
    # U=3, 3/4=0.75
    np.testing.assert_allclose(result.values, 0.75)


# LOOKS WRONG: AUC is stated to equal the probability that an event's forecast is higher than a non-event's, I would expect P(higher) + 0.5 * P(tie), because the documented average ranking gives ties half credit.

# NOT SETTLED: the weighted AUC has no formula (the documented U and rank sum are unweighted), so should each event/non-event pair be weighted by the product of its two sample weights, or by some other rule?
