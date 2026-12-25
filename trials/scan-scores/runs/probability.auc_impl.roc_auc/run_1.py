import numpy as np
import pytest
import xarray as xr

from scores.probability.auc_impl import roc_auc


def _sample(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["sample"])


def _grid(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["station", "time"],
        coords={"station": ["a", "b"], "time": [0, 1, 2, 3]},
    )


def _two_station_data():
    fcst = _grid([[0.1, 0.4, 0.35, 0.8], [0.9, 0.8, 0.3, 0.1]])
    obs = _grid([[0, 0, 1, 1], [0, 0, 1, 1]])
    return fcst, obs


def test_perfect_discrimination():
    # ranks of events are 3, 4: U = 7 - 2*3/2 = 4; AUC = 4 / (2*2) = 1
    result = roc_auc(_sample([0.9, 0.8, 0.3, 0.1]), _sample([1, 1, 0, 0]))
    assert result.dims == ()
    assert result.item() == pytest.approx(1.0)


def test_reversed_discrimination():
    # ranks of events are 1, 2: U = 3 - 3 = 0; AUC = 0
    result = roc_auc(_sample([0.1, 0.2, 0.8, 0.9]), _sample([1, 1, 0, 0]))
    assert result.item() == pytest.approx(0.0)


def test_partial_discrimination():
    # ranks of events (0.35, 0.8) are 2, 4: U = 6 - 3 = 3; AUC = 3/4
    result = roc_auc(_sample([0.1, 0.4, 0.35, 0.8]), _sample([0, 0, 1, 1]))
    assert result.item() == pytest.approx(0.75)


def test_ties_use_average_ranks():
    # ranks 1, 3, 3, 3, 5: R1 = 3+3+5 = 11; U = 11 - 3*4/2 = 5; AUC = 5/(3*2)
    result = roc_auc(_sample([0.2, 0.5, 0.5, 0.5, 0.9]), _sample([0, 0, 1, 1, 1]))
    assert result.item() == pytest.approx(5 / 6)


def test_all_forecasts_tied():
    # all ranks 2.5: R1 = 5; U = 5 - 3 = 2; AUC = 2/4
    result = roc_auc(_sample([0.3, 0.3, 0.3, 0.3]), _sample([1, 0, 1, 0]))
    assert result.item() == pytest.approx(0.5)


def test_unbalanced_classes():
    # one event at rank 3 of 5: U = 3 - 1 = 2; AUC = 2/(1*4)
    result = roc_auc(_sample([0.1, 0.2, 0.5, 0.7, 0.9]), _sample([0, 0, 1, 0, 0]))
    assert result.item() == pytest.approx(0.5)


def test_boundary_probabilities_accepted():
    # event 1.0 beats non-event 0.0: AUC = 1
    result = roc_auc(_sample([0.0, 1.0]), _sample([0, 1]))
    assert result.item() == pytest.approx(1.0)


def test_matches_pairwise_probability_with_many_ties():
    rng = np.random.default_rng(42)
    f = rng.integers(0, 11, size=200) / 10
    o = rng.integers(0, 2, size=200)
    # fraction of (event, non-event) pairs won, ties counting one half
    diff = f[o == 1][:, None] - f[o == 0][None, :]
    expected = np.mean((diff > 0) + 0.5 * (diff == 0))
    result = roc_auc(_sample(f), _sample(o))
    assert result.item() == pytest.approx(expected)


def test_nans_excluded_pairwise():
    # remaining (0.9,1), (0.3,0), (0.2,1): one of two pairs won = 0.5
    fcst = _sample([0.9, np.nan, 0.3, 0.6, 0.2])
    obs = _sample([1, 0, 0, np.nan, 1])
    assert roc_auc(fcst, obs).item() == pytest.approx(0.5)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_returns_nan(label):
    result = roc_auc(_sample([0.2, 0.6, 0.7]), _sample([label] * 3))
    assert np.isnan(result.item())


def test_reduce_all_by_default():
    fcst, obs = _two_station_data()
    # pooled event wins: 0.35->1, 0.8->2.5, 0.3->1, 0.1->0.5; total 5/(4*4)
    result = roc_auc(fcst, obs)
    assert result.dims == ()
    assert result.item() == pytest.approx(5 / 16)


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_dimension_selection(kwargs):
    fcst, obs = _two_station_data()
    result = roc_auc(fcst, obs, **kwargs)
    assert result.dims == ("station",)
    # a: U/(n1*n0) = 3/4; b: every event below every non-event = 0
    assert result.sel(station="a").item() == pytest.approx(0.75)
    assert result.sel(station="b").item() == pytest.approx(0.0)


def test_single_class_slice_does_not_affect_other_slices():
    fcst, _ = _two_station_data()
    obs = _grid([[0, 0, 1, 1], [1, 1, 1, 1]])
    result = roc_auc(fcst, obs, preserve_dims="station")
    assert result.sel(station="a").item() == pytest.approx(0.75)
    assert np.isnan(result.sel(station="b").item())


def test_weighted_auc():
    # weighted trapezoidal ROC = pairwise wins weighted by w_event * w_nonevent
    # wins: 3*1 + 4*1 + 4*2 = 15; total (3+4)*(1+2) = 21
    result = roc_auc(
        _sample([0.1, 0.4, 0.35, 0.8]),
        _sample([0, 0, 1, 1]),
        weights=_sample([1, 2, 3, 4]),
    )
    assert result.item() == pytest.approx(15 / 21)


def test_weighted_auc_with_ties():
    # 0.5*(2*3) + 2*1 + 4*3 + 4*1 = 21; total (2+4)*(3+1) = 24
    result = roc_auc(
        _sample([0.5, 0.5, 0.2, 0.9]),
        _sample([1, 0, 0, 1]),
        weights=_sample([2, 3, 1, 4]),
    )
    assert result.item() == pytest.approx(21 / 24)


def test_constant_weights_match_unweighted():
    # scaling cancels in the ratio: AUC stays 3/4
    result = roc_auc(
        _sample([0.1, 0.4, 0.35, 0.8]),
        _sample([0, 0, 1, 1]),
        weights=_sample([0.2, 0.2, 0.2, 0.2]),
    )
    assert result.item() == pytest.approx(0.75)


def test_zero_weight_excludes_sample():
    # dropping the non-event at 0.4 leaves both events above 0.1: AUC = 1
    result = roc_auc(
        _sample([0.1, 0.4, 0.35, 0.8]),
        _sample([0, 0, 1, 1]),
        weights=_sample([1, 0, 1, 1]),
    )
    assert result.item() == pytest.approx(1.0)


def test_weights_broadcast_across_dimensions():
    fcst, obs = _two_station_data()
    weights = xr.DataArray([1.0, 3.0], dims=["station"], coords={"station": ["a", "b"]})
    # a events: 1 + 3.5 = 4.5 (times 1); b events: 1 + 0.5 = 1.5 (times 3)
    # total wins 4.5 + 4.5 = 9; denominator (1+1+3+3)^2 = 64
    result = roc_auc(fcst, obs, weights=weights)
    assert result.item() == pytest.approx(9 / 64)


def test_check_args_false_gives_same_result():
    result = roc_auc(_sample([0.1, 0.4, 0.35, 0.8]), _sample([0, 0, 1, 1]), check_args=False)
    # U = 6 - 3 = 3; AUC = 3/4
    assert result.item() == pytest.approx(0.75)


def test_preserve_all_raises():
    with pytest.raises(ValueError):
        roc_auc(_sample([0.2, 0.8]), _sample([0, 1]), preserve_dims="all")


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_forecast_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        roc_auc(_sample([bad, 0.8]), _sample([0, 1]))


@pytest.mark.parametrize("bad", [2, 0.5, -1])
def test_non_binary_obs_raises(bad):
    with pytest.raises(ValueError):
        roc_auc(_sample([0.2, 0.8]), _sample([bad, 1]))


@pytest.mark.parametrize("weights", [[-1, 1], [np.nan, 1], [0, 0]])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        roc_auc(_sample([0.2, 0.8]), _sample([0, 1]), weights=_sample(weights))


# LOOKS WRONG: AUC is stated to equal the probability that an event's forecast is higher than a non-event's; I would expect P(higher) + 0.5 * P(tied), because the documented average ranking gives ties half credit.
