import numpy as np
import pytest
import xarray as xr

from scores.probability.auc_impl import roc_auc


def da(values, dims=("sample",), coords=None):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims), coords=coords)


def two_station_data():
    coords = {"station": ["a", "b"], "time": [0, 1, 2, 3]}
    fcst = da([[0.1, 0.4, 0.35, 0.8], [0.9, 0.8, 0.3, 0.1]], ("station", "time"), coords)
    obs = da([[0, 0, 1, 1], [0, 0, 1, 1]], ("station", "time"), coords)
    return fcst, obs


def test_perfect_discrimination():
    # ranks of events = 3, 4; U = 7 - 3 = 4; AUC = 4 / (2 * 2) = 1
    result = roc_auc(da([0.9, 0.8, 0.3, 0.1]), da([1, 1, 0, 0]))
    assert result.dims == ()
    assert result.item() == pytest.approx(1.0)


def test_reversed_discrimination():
    # ranks of events = 1, 2; U = 3 - 3 = 0; AUC = 0
    result = roc_auc(da([0.1, 0.2, 0.8, 0.9]), da([1, 1, 0, 0]))
    assert result.item() == pytest.approx(0.0)


def test_partial_discrimination():
    # ranks = 1, 3, 2, 4; R1 = 2 + 4 = 6; U = 6 - 3 = 3; AUC = 3 / 4
    result = roc_auc(da([0.1, 0.4, 0.35, 0.8]), da([0, 0, 1, 1]))
    assert result.item() == pytest.approx(0.75)


def test_all_forecasts_tied():
    # every rank = 2.5; R1 = 5; U = 5 - 3 = 2; AUC = 2 / 4
    result = roc_auc(da([0.3, 0.3, 0.3, 0.3]), da([1, 0, 1, 0]))
    assert result.item() == pytest.approx(0.5)


def test_ties_use_average_rank():
    # ranks = 1, 3, 3, 3, 5; R1 = 3 + 3 + 5 = 11; U = 11 - 6 = 5; AUC = 5 / (3 * 2)
    result = roc_auc(da([0.2, 0.5, 0.5, 0.5, 0.9]), da([0, 0, 1, 1, 1]))
    assert result.item() == pytest.approx(5 / 6)


def test_unbalanced_classes():
    # rank of the single event = 4; U = 4 - 1 = 3; AUC = 3 / (1 * 4)
    result = roc_auc(da([0.5, 0.2, 0.4, 0.6, 0.1]), da([1, 0, 0, 0, 0]))
    assert result.item() == pytest.approx(0.75)


def test_boundary_probabilities_accepted():
    # event at 1, non-event at 0; AUC = 1
    result = roc_auc(da([0.0, 1.0]), da([0, 1]))
    assert result.item() == pytest.approx(1.0)


def test_matches_pairwise_definition_on_random_data():
    rng = np.random.default_rng(0)
    fcst = rng.integers(0, 11, size=200) / 10
    obs = rng.integers(0, 2, size=200)
    # AUC = mean over (event, non-event) pairs of 1 if greater, 0.5 if tied, else 0
    diff = fcst[obs == 1][:, None] - fcst[obs == 0][None, :]
    expected = np.mean((diff > 0) + 0.5 * (diff == 0))
    result = roc_auc(da(fcst), da(obs))
    assert result.item() == pytest.approx(expected)


def test_nans_excluded_pairwise():
    # kept (f, o): (.9,1), (.3,0), (.2,1), (.8,0); R1 = 4 + 1 = 5; U = 2; AUC = 2 / 4
    fcst = da([0.9, np.nan, 0.3, 0.6, 0.2, 0.8])
    obs = da([1, 1, 0, np.nan, 1, 0])
    assert roc_auc(fcst, obs).item() == pytest.approx(0.5)


@pytest.mark.parametrize("value", [0, 1])
def test_single_class_returns_nan(value):
    result = roc_auc(da([0.2, 0.5, 0.7]), da([value] * 3))
    assert np.isnan(result.item())


def test_single_class_slice_is_nan_only_for_that_slice():
    fcst, obs = two_station_data()
    obs.loc[{"station": "b"}] = 1
    result = roc_auc(fcst, obs, preserve_dims="station")
    # station a: U = 3, AUC = 3 / 4; station b has no non-events
    assert result.sel(station="a").item() == pytest.approx(0.75)
    assert np.isnan(result.sel(station="b").item())


def test_default_reduces_all_dims():
    # sorted: .1(0),.1(1) rank 1.5; .3(1) 3; .35(1) 4; .4(0) 5; .8(1),.8(0) 6.5; .9(0) 8
    # R1 = 1.5 + 3 + 4 + 6.5 = 15; U = 15 - 10 = 5; AUC = 5 / 16
    fcst, obs = two_station_data()
    result = roc_auc(fcst, obs)
    assert result.dims == ()
    assert result.item() == pytest.approx(5 / 16)


@pytest.mark.parametrize("kwargs", [{"preserve_dims": "station"}, {"reduce_dims": "time"}])
def test_dimension_selection(kwargs):
    fcst, obs = two_station_data()
    result = roc_auc(fcst, obs, **kwargs)
    assert result.dims == ("station",)
    # a: U = 3, AUC = 3 / 4; b: event ranks 2, 1, U = 3 - 3 = 0
    assert result.sel(station="a").item() == pytest.approx(0.75)
    assert result.sel(station="b").item() == pytest.approx(0.0)


def test_weighted_samples():
    # winning pair weights: .9 beats .6, .2 -> 1*2 + 1*1 = 3; .3 beats .2 -> 3*1 = 3
    # AUC = 6 / ((1 + 3) * (2 + 1)) = 0.5
    result = roc_auc(da([0.9, 0.3, 0.6, 0.2]), da([1, 1, 0, 0]), weights=da([1, 3, 2, 1]))
    assert result.item() == pytest.approx(0.5)


def test_weighted_ties():
    # tie pair: 0.5 * 2 * 3 = 3; winning pair: 2 * 1 = 2; AUC = 5 / (2 * 4)
    result = roc_auc(da([0.5, 0.5, 0.1]), da([1, 0, 0]), weights=da([2, 3, 1]))
    assert result.item() == pytest.approx(0.625)


def test_zero_weights_exclude_samples():
    # only (.9,1) and (.1,0) remain; AUC = 1
    result = roc_auc(da([0.9, 0.1, 0.05, 0.95]), da([1, 0, 1, 0]), weights=da([1, 1, 0, 0]))
    assert result.item() == pytest.approx(1.0)


def test_weights_broadcast_across_dimension():
    fcst, obs = two_station_data()
    weights = da([1, 3], ("station",), {"station": ["a", "b"]})
    # event .35 (w1): 1; event .8 (w1): 1 + 1 + 0.5*3 = 3.5
    # event .3 (w3): 3*1 = 3; event .1 (w3): 0.5*3*1 = 1.5
    # AUC = 9 / (8 * 8)
    result = roc_auc(fcst, obs, weights=weights)
    assert result.item() == pytest.approx(9 / 64)


def test_dataset_inputs():
    fcst = xr.Dataset({"x": da([0.1, 0.4, 0.35, 0.8])})
    obs = xr.Dataset({"x": da([0, 0, 1, 1])})
    # U = 6 - 3 = 3; AUC = 3 / 4
    result = roc_auc(fcst, obs)
    assert result["x"].item() == pytest.approx(0.75)


def test_check_args_false_gives_same_value():
    # U = 6 - 3 = 3; AUC = 3 / 4
    result = roc_auc(da([0.1, 0.4, 0.35, 0.8]), da([0, 0, 1, 1]), check_args=False)
    assert result.item() == pytest.approx(0.75)


def test_preserve_all_raises():
    with pytest.raises(ValueError):
        roc_auc(da([0.2, 0.8]), da([0, 1]), preserve_dims="all")


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_forecast_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        roc_auc(da([bad, 0.8]), da([0, 1]))


def test_non_binary_obs_raises():
    with pytest.raises(ValueError):
        roc_auc(da([0.2, 0.8]), da([0, 2]))


@pytest.mark.parametrize("weights", [[-1, 1], [np.nan, 1], [0, 0]])
def test_invalid_weights_raise(weights):
    with pytest.raises(ValueError):
        roc_auc(da([0.2, 0.8]), da([0, 1]), weights=da(weights))


# LOOKS WRONG: AUC is stated to equal the probability that an event's forecast is higher than a non-event's, I would expect P(higher) + 0.5 * P(tied), because the documented average ranking gives ties half credit.
