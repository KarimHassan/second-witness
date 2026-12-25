import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value

# Shared sample: 10 times, 4 events, so obar = 0.4
OBS = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
# Binary forecast: 3 of 4 events hit (H = 0.75), 1 of 6 non-events forecast (F = 1/6)
FCST_BIN = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
# Probability forecast:
#   t=0.2: H = 3/4, F = 3/6
#   t=0.4: H = 3/4, F = 1/6
#   t=0.8: H = 1/4, F = 0
FCST_PROB = [0.9, 0.7, 0.5, 0.1, 0.7, 0.3, 0.3, 0.1, 0.1, 0.1]

ALPHAS = [0.1, 0.2, 0.4, 0.7, 0.9]
# num = min(a, .4) - (1/6)*a*.6 + .75*.4*(1-a) - .4 = min(a, .4) - .4a - .1
# den = min(a, .4) - .4a
EXPECTED_BIN = [
    -2 / 3,  # a=.1: -0.04 / 0.06
    1 / 6,  # a=.2: 0.02 / 0.12
    7 / 12,  # a=.4: 0.14 / 0.24
    1 / 6,  # a=.7: 0.02 / 0.12
    -3 / 2,  # a=.9: -0.06 / 0.04
]

PROB_ALPHAS = [0.2, 0.4, 0.8]
THRESHOLDS = [0.2, 0.4, 0.8]
# rows: cost-loss ratio; columns: threshold
# num = min(a, .4) - F*a*.6 + H*.4*(1-a) - .4; den = min(a, .4) - .4a
EXPECTED_PROB = np.array(
    [
        # a=.2, den=.12: -.02/.12, .02/.12, -.12/.12
        [-1 / 6, 1 / 6, -1.0],
        # a=.4, den=.24: .06/.24, .14/.24, .06/.24
        [0.25, 7 / 12, 0.25],
        # a=.8, den=.08: -.18/.08, -.02/.08, .02/.08
        [-2.25, -0.25, 0.25],
    ]
)


def da(values):
    return xr.DataArray(np.array(values), dims=["time"], coords={"time": np.arange(len(values))})


def prob_call(**kwargs):
    return relative_economic_value(
        da(FCST_PROB),
        da(OBS),
        cost_loss_ratios=PROB_ALPHAS,
        probability_thresholds=THRESHOLDS,
        **kwargs,
    )


def test_binary_values_match_equation():
    result = relative_economic_value(da(FCST_BIN), da(OBS), cost_loss_ratios=ALPHAS)
    assert isinstance(result, xr.DataArray)
    assert result.dims == ("cost_loss_ratio",)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, ALPHAS)
    np.testing.assert_allclose(result.values, EXPECTED_BIN)


def test_scalar_cost_loss_ratio():
    result = relative_economic_value(da(FCST_BIN), da(OBS), cost_loss_ratios=0.4)
    # a=.4: 0.14 / 0.24 = 7/12
    np.testing.assert_allclose(np.ravel(result.values), [7 / 12])


def test_perfect_forecast_is_one():
    result = relative_economic_value(da(OBS), da(OBS), cost_loss_ratios=ALPHAS)
    # H=1, F=0: num = min - .4a = den
    np.testing.assert_allclose(result.values, np.ones(5))


def test_always_yes_forecast():
    result = relative_economic_value(da([1] * 10), da(OBS), cost_loss_ratios=[0.2, 0.7])
    # H=F=1. a=.2: (.2 - .12 + .32 - .4)/.12 = 0
    # a=.7: (.4 - .42 + .12 - .4)/.12 = -2.5
    np.testing.assert_allclose(result.values, [0.0, -2.5], atol=1e-12)


def test_never_yes_forecast():
    result = relative_economic_value(da([0] * 10), da(OBS), cost_loss_ratios=[0.2, 0.7])
    # H=F=0. a=.2: (.2 - .4)/.12 = -5/3
    # a=.7: (.4 - .4)/.12 = 0
    np.testing.assert_allclose(result.values, [-5 / 3, 0.0], atol=1e-12)


def test_default_cost_loss_ratios_are_percentiles():
    result = relative_economic_value(da(FCST_BIN), da(OBS))
    alphas = np.arange(1, 100) / 100
    np.testing.assert_allclose(result["cost_loss_ratio"].values, alphas)
    # equation reduced for this sample: (min(a,.4) - .4a - .1) / (min(a,.4) - .4a)
    den = np.minimum(alphas, 0.4) - 0.4 * alphas
    np.testing.assert_allclose(result.values, (den - 0.1) / den)


def test_probabilistic_values_for_each_threshold():
    result = prob_call()
    assert set(result.dims) == {"cost_loss_ratio", "probability_threshold"}
    result = result.transpose("cost_loss_ratio", "probability_threshold")
    np.testing.assert_allclose(result["probability_threshold"].values, THRESHOLDS)
    np.testing.assert_allclose(result.values, EXPECTED_PROB)


def test_threshold_is_inclusive():
    result = relative_economic_value(
        da([0.5, 0.2]), da([1, 0]), cost_loss_ratios=[0.3], probability_thresholds=[0.5]
    )
    # 0.5 >= 0.5 is a yes, so H=1, F=0 and REV=1
    np.testing.assert_allclose(np.ravel(result.values), [1.0])


def test_custom_dimension_names():
    result = prob_call(probability_threshold_dim="pt", cost_loss_dim="cl")
    assert set(result.dims) == {"pt", "cl"}
    np.testing.assert_allclose(result.transpose("cl", "pt").values, EXPECTED_PROB)


def test_maximum_rev():
    result = prob_call(generate_maximum_rev=True)
    assert isinstance(result, xr.Dataset)
    # row maxima of EXPECTED_PROB
    np.testing.assert_allclose(result["maximum"].values, [1 / 6, 7 / 12, 0.25])


def test_equilibrium_point_rev():
    result = prob_call(generate_equilibrium_point_rev=True)
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 1
    values = list(result.data_vars.values())[0].values
    # diagonal of EXPECTED_PROB (threshold equals cost-loss ratio)
    np.testing.assert_allclose(values, [-1 / 6, 7 / 12, 0.25])


def test_probability_threshold_outputs():
    result = prob_call(probability_threshold_outputs=[0.4])
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 1
    values = list(result.data_vars.values())[0].values
    # t=0.4 column of EXPECTED_PROB
    np.testing.assert_allclose(values, [1 / 6, 7 / 12, -0.25])


def _station_data():
    fcst = xr.concat([da(FCST_BIN), da(OBS)], dim=xr.DataArray(["a", "b"], dims="station", name="station"))
    obs = xr.concat([da(OBS), da(OBS)], dim=xr.DataArray(["a", "b"], dims="station", name="station"))
    return fcst, obs


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["station"]}, {"reduce_dims": ["time"]}])
def test_preserve_and_reduce_dims(kwargs):
    fcst, obs = _station_data()
    result = relative_economic_value(fcst, obs, cost_loss_ratios=ALPHAS, **kwargs)
    assert set(result.dims) == {"station", "cost_loss_ratio"}
    np.testing.assert_allclose(result.sel(station="a").values, EXPECTED_BIN)
    np.testing.assert_allclose(result.sel(station="b").values, np.ones(5))


def test_default_reduces_all_dims():
    fcst, obs = _station_data()
    result = relative_economic_value(fcst, obs, cost_loss_ratios=[0.4])
    # pooled: obar=.4, H=7/8, F=1/12
    # num = .4 - (1/12)*.4*.6 + (7/8)*.4*.6 - .4 = .19; den = .24
    np.testing.assert_allclose(result.values, [19 / 24])


def test_weights():
    weights = da([1, 1, 1, 2, 1, 1, 1, 1, 1, 1])
    result = relative_economic_value(da(FCST_BIN), da(OBS), cost_loss_ratios=[0.2, 0.4], weights=weights)
    # weighted: obar=5/11, H=3/5, F=1/6
    # a=.2: (-.6/11) / (1.2/11) = -.5
    # a=.4: (.8/11) / (2.4/11) = 1/3
    np.testing.assert_allclose(result.values, [-0.5, 1 / 3])


@pytest.mark.parametrize(
    "fcst, obs, kwargs",
    [
        (FCST_PROB, OBS, {}),
        ([1.2] + FCST_PROB[1:], OBS, {"probability_thresholds": [0.5]}),
        (FCST_BIN, [2] + OBS[1:], {}),
        (FCST_BIN, OBS, {"cost_loss_ratios": [0.5, 0.2]}),
        (FCST_BIN, OBS, {"cost_loss_ratios": [0.2, 0.2]}),
        (FCST_BIN, OBS, {"cost_loss_ratios": [0.2, 1.2]}),
        (FCST_PROB, OBS, {"probability_thresholds": [0.5, 0.2]}),
        (FCST_PROB, OBS, {"probability_thresholds": [-0.1, 0.5]}),
        (FCST_BIN, OBS, {"cost_loss_dim": "time"}),
        (FCST_PROB, OBS, {"probability_thresholds": [0.5], "probability_threshold_dim": "time"}),
        (FCST_BIN, OBS, {"reduce_dims": ["time"], "preserve_dims": ["time"]}),
        (FCST_PROB, OBS, {"probability_thresholds": [0.5], "probability_threshold_outputs": [0.3]}),
        (
            FCST_PROB,
            OBS,
            {
                "probability_thresholds": [0.2, 0.5],
                "cost_loss_ratios": [0.2, 0.4],
                "generate_equilibrium_point_rev": True,
            },
        ),
    ],
)
def test_invalid_arguments_raise(fcst, obs, kwargs):
    with pytest.raises(ValueError):
        relative_economic_value(da(fcst), da(obs), **kwargs)


# NOT SETTLED: the names of the Dataset variables for probability_threshold_outputs and the equilibrium point are not stated; what should each be called?
# NOT SETTLED: handling of NaN in fcst or obs is not stated; should pairs be dropped jointly before computing the base rate, H and F, or should NaN propagate?
