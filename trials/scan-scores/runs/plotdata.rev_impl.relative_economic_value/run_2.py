import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value

# Base data: TP=2, FN=1, FP=1, TN=6, so obar=0.3, H=2/3, F=1/7
OBS = [1, 1, 0, 1, 0, 0, 0, 0, 0, 0]
BINARY = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
PROB = [0.9, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.1, 0.0, 0.0]

ALPHAS = [0.1, 0.2, 0.5, 0.8]
# REV = (min(a, .3) - F*a*.7 + H*.3*(1-a) - .3) / (min(a, .3) - .3*a)
# denominators for ALPHAS: .07, .14, .15, .06
BINARY_REV = [
    -3 / 7,  # (.1-.01+.18-.3 = -.03) / .07
    2 / 7,  # (.2-.02+.16-.3 = .04) / .14
    1 / 3,  # (.3-.05+.10-.3 = .05) / .15
    -2 / 3,  # (.3-.08+.04-.3 = -.04) / .06
]
# threshold .2: TP=3, FP=3, H=1, F=3/7
T02 = [
    4 / 7,  # (.1-.03+.27-.3 = .04) / .07
    4 / 7,  # (.2-.06+.24-.3 = .08) / .14
    0.0,  # (.3-.15+.15-.3 = 0) / .15
    -3.0,  # (.3-.24+.06-.3 = -.18) / .06
]
# threshold .5: identical contingency table to BINARY
T05 = BINARY_REV
# threshold .8: TP=1, FP=0, H=1/3, F=0
T08 = [
    -11 / 7,  # (.1-0+.09-.3 = -.11) / .07
    -1 / 7,  # (.2-0+.08-.3 = -.02) / .14
    1 / 3,  # (.3-0+.05-.3 = .05) / .15
    1 / 3,  # (.3-0+.02-.3 = .02) / .06
]
THRESHOLDS = [0.2, 0.5, 0.8]
# column-wise maximum of T02, T05, T08
MAXIMUM = [4 / 7, 4 / 7, 1 / 3, 1 / 3]


def da(values):
    return xr.DataArray(values, dims=["time"])


def curve(result, dim="cost_loss_ratio"):
    assert result.dims == (dim,)
    return result.values


def test_binary_matches_equation():
    result = relative_economic_value(da(BINARY), da(OBS), cost_loss_ratios=ALPHAS)
    np.testing.assert_allclose(curve(result), BINARY_REV)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, ALPHAS)


def test_cost_loss_equal_to_base_rate():
    result = relative_economic_value(da(BINARY), da(OBS), cost_loss_ratios=[0.3])
    # (.3 - .03 + .14 - .3 = .11) / (.3 - .09 = .21)
    np.testing.assert_allclose(curve(result), [11 / 21])


def test_scalar_cost_loss_ratio():
    result = relative_economic_value(da(BINARY), da(OBS), cost_loss_ratios=0.5)
    # .05 / .15
    np.testing.assert_allclose(np.ravel(result.values), [1 / 3])


def test_default_cost_loss_ratios_are_percentiles():
    result = relative_economic_value(da(BINARY), da(OBS))
    a = np.arange(1, 100) / 100
    # F*(1-obar) = .1 and H*obar = .2
    expected = (np.minimum(a, 0.3) - 0.1 * a + 0.2 * (1 - a) - 0.3) / (np.minimum(a, 0.3) - 0.3 * a)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, a)
    np.testing.assert_allclose(curve(result), expected)


def test_perfect_forecast_is_one():
    result = relative_economic_value(da(OBS), da(OBS), cost_loss_ratios=ALPHAS)
    # H=1, F=0: numerator equals denominator
    np.testing.assert_allclose(curve(result), np.ones(4))


@pytest.mark.parametrize("constant", [0, 1])
def test_constant_forecast(constant):
    result = relative_economic_value(da([constant] * 10), da(OBS), cost_loss_ratios=ALPHAS)
    # never act: expense .3; always act: expense a; value = (min(a,.3) - expense)/(min(a,.3) - .3a)
    if constant == 0:
        # a=.1: -.2/.07; a=.2: -.1/.14; a>=.3: 0
        expected = [-20 / 7, -5 / 7, 0.0, 0.0]
    else:
        # a<=.3: 0; a=.5: -.2/.15; a=.8: -.5/.06
        expected = [0.0, 0.0, -4 / 3, -25 / 3]
    np.testing.assert_allclose(curve(result), expected, atol=1e-12)


def test_probability_thresholds_each_curve():
    result = relative_economic_value(
        da(PROB), da(OBS), cost_loss_ratios=ALPHAS, probability_thresholds=THRESHOLDS
    )
    assert set(result.dims) == {"cost_loss_ratio", "probability_threshold"}
    np.testing.assert_allclose(result["probability_threshold"].values, THRESHOLDS)
    actual = result.transpose("probability_threshold", "cost_loss_ratio").values
    np.testing.assert_allclose(actual, [T02, T05, T08], atol=1e-12)


def test_maximum_rev():
    result = relative_economic_value(
        da(PROB),
        da(OBS),
        cost_loss_ratios=ALPHAS,
        probability_thresholds=THRESHOLDS,
        generate_maximum_rev=True,
    )
    assert isinstance(result, xr.Dataset)
    np.testing.assert_allclose(curve(result["maximum"]), MAXIMUM)


def test_documented_example_maximum():
    result = relative_economic_value(
        da([0.2, 0.8, 0.6, 0.1, 0.9]),
        da([0, 1, 0, 0, 1]),
        cost_loss_ratios=[0.1, 0.3, 0.5, 0.7, 0.9],
        probability_thresholds=[0.3, 0.5, 0.7],
        generate_maximum_rev=True,
    )
    # threshold .7 reproduces obs exactly, so REV=1 everywhere
    np.testing.assert_allclose(result["maximum"].values, np.ones(5))


def test_equilibrium_point_rev():
    result = relative_economic_value(
        da(PROB),
        da(OBS),
        cost_loss_ratios=THRESHOLDS,
        probability_thresholds=THRESHOLDS,
        generate_equilibrium_point_rev=True,
    )
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 1
    values = result[list(result.data_vars)[0]]
    # (t=.2, a=.2)=4/7; (t=.5, a=.5)=1/3; (t=.8, a=.8)=1/3
    np.testing.assert_allclose(np.ravel(values.values), [4 / 7, 1 / 3, 1 / 3])


def test_probability_threshold_outputs():
    result = relative_economic_value(
        da(PROB),
        da(OBS),
        cost_loss_ratios=ALPHAS,
        probability_thresholds=THRESHOLDS,
        probability_threshold_outputs=[0.2, 0.8],
    )
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 2
    curves = [np.ravel(result[name].values) for name in result.data_vars]
    for expected in (T02, T08):
        assert sum(np.allclose(c, expected) for c in curves) == 1


def stations():
    fcst = xr.DataArray([BINARY, OBS], dims=["station", "time"], coords={"station": ["a", "b"]})
    obs = xr.DataArray([OBS, OBS], dims=["station", "time"], coords={"station": ["a", "b"]})
    return fcst, obs


@pytest.mark.parametrize("kwargs", [{"reduce_dims": "time"}, {"preserve_dims": "station"}])
def test_preserved_dimension(kwargs):
    fcst, obs = stations()
    result = relative_economic_value(fcst, obs, cost_loss_ratios=ALPHAS, **kwargs)
    assert set(result.dims) == {"station", "cost_loss_ratio"}
    np.testing.assert_allclose(result.sel(station="a").values, BINARY_REV)
    # station b is a perfect forecast
    np.testing.assert_allclose(result.sel(station="b").values, np.ones(4))


def test_all_dimensions_reduced_pools_contingency_table():
    fcst, obs = stations()
    result = relative_economic_value(fcst, obs, cost_loss_ratios=[0.5])
    # TP=5, FN=1, FP=1, TN=13: obar=.3, H=5/6, F=1/14
    # (.3 - .025 + .125 - .3 = .1) / .15
    np.testing.assert_allclose(curve(result), [2 / 3])


def test_weights():
    result = relative_economic_value(
        da([1, 0, 1, 0]), da([1, 1, 0, 0]), cost_loss_ratios=[0.2, 0.5], weights=da([1, 2, 3, 4])
    )
    # weighted obar=3/10, H=1/3, F=3/7
    # a=.2: (.2-.06+.08-.3 = -.08)/.14; a=.5: (.3-.15+.05-.3 = -.1)/.15
    np.testing.assert_allclose(curve(result), [-4 / 7, -2 / 3])


def test_custom_dimension_names():
    result = relative_economic_value(
        da(PROB),
        da(OBS),
        cost_loss_ratios=ALPHAS,
        probability_thresholds=THRESHOLDS,
        probability_threshold_dim="pt",
        cost_loss_dim="cl",
    )
    assert set(result.dims) == {"pt", "cl"}
    np.testing.assert_allclose(result.transpose("pt", "cl").values, [T02, T05, T08], atol=1e-12)


@pytest.mark.parametrize(
    "fcst, obs, kwargs",
    [
        (PROB, OBS, {}),
        ([1.2] + PROB[1:], OBS, {"probability_thresholds": [0.5]}),
        (BINARY, [2] + OBS[1:], {}),
        (BINARY, OBS, {"cost_loss_ratios": [0.5, 0.2]}),
        (BINARY, OBS, {"cost_loss_ratios": [0.2, 0.2]}),
        (BINARY, OBS, {"cost_loss_ratios": [1.1]}),
        (PROB, OBS, {"probability_thresholds": [0.5, 0.2]}),
        (PROB, OBS, {"probability_thresholds": [-0.1, 0.5]}),
        (BINARY, OBS, {"reduce_dims": "time", "preserve_dims": "time"}),
        (BINARY, OBS, {"cost_loss_dim": "time"}),
        (PROB, OBS, {"probability_thresholds": [0.5], "probability_threshold_dim": "time"}),
        (PROB, OBS, {"probability_thresholds": [0.5], "probability_threshold_outputs": [0.3]}),
        (
            PROB,
            OBS,
            {
                "probability_thresholds": [0.2, 0.5],
                "cost_loss_ratios": [0.2, 0.6],
                "generate_equilibrium_point_rev": True,
            },
        ),
    ],
)
def test_invalid_arguments_raise(fcst, obs, kwargs):
    with pytest.raises(ValueError):
        relative_economic_value(da(fcst), da(obs), **kwargs)


# LOOKS WRONG: cost_loss_ratios may lie anywhere in [0, 1] including the endpoints, but I would expect (0, 1) or a stated result at 0 and 1, because the equation's denominator min(a, obar) - obar*a is zero there.

# NOT SETTLED: missing values in fcst or obs are not addressed; should a NaN pair be dropped from the contingency table, make the result NaN, or be rejected?
