import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]

# For FCST/OBS: obar = 2/5 = 0.4, H = 2/2 = 1, F = 1/3
# a=0.1: (0.1 - 0.02 + 0.36 - 0.4) / (0.1 - 0.04) = 0.04/0.06 = 2/3
# a=0.3: (0.3 - 0.06 + 0.28 - 0.4) / (0.3 - 0.12) = 0.12/0.18 = 2/3
# a=0.5: (0.4 - 0.10 + 0.20 - 0.4) / (0.4 - 0.20) = 0.10/0.20 = 1/2
# a=0.7: (0.4 - 0.14 + 0.12 - 0.4) / (0.4 - 0.28) = -0.02/0.12 = -1/6
# a=0.9: (0.4 - 0.18 + 0.04 - 0.4) / (0.4 - 0.36) = -0.14/0.04 = -7/2
BINARY_EXPECTED = [2 / 3, 2 / 3, 1 / 2, -1 / 6, -7 / 2]


def da(values):
    return xr.DataArray(values, dims=["time"])


FCST = da([0, 1, 1, 0, 1])
OBS = da([0, 1, 0, 0, 1])
PROB = da([0.2, 0.8, 0.6, 0.1, 0.9])


def check(result, expected, dim="cost_loss_ratio"):
    assert result.dims == (dim,)
    np.testing.assert_allclose(result.values, expected, atol=1e-10)


def test_binary_forecast_matches_equation():
    result = relative_economic_value(FCST, OBS, cost_loss_ratios=ALPHAS)
    check(result, BINARY_EXPECTED)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, ALPHAS)


def test_scalar_cost_loss_ratio():
    result = relative_economic_value(FCST, OBS, cost_loss_ratios=0.5)
    # a=0.5 value derived above: 1/2
    np.testing.assert_allclose(np.ravel(result.values), [0.5])


def test_perfect_forecast_has_value_one():
    # H=1, F=0: numerator = min(a,obar) - obar*a = denominator
    result = relative_economic_value(OBS, OBS, cost_loss_ratios=ALPHAS)
    check(result, [1, 1, 1, 1, 1])


def test_always_no_forecast():
    # H=0, F=0, obar=0.4: (min(a,0.4) - 0.4) / (min(a,0.4) - 0.4a)
    # a=0.1: -0.3/0.06 = -5; a=0.3: -0.1/0.18 = -5/9; a>0.4: 0
    result = relative_economic_value(da([0, 0, 0, 0, 0]), OBS, cost_loss_ratios=ALPHAS)
    check(result, [-5, -5 / 9, 0, 0, 0])


def test_always_yes_forecast():
    # H=1, F=1: numerator = min(a,0.4) - a
    # a<0.4: 0; a=0.5: -0.1/0.2; a=0.7: -0.3/0.12; a=0.9: -0.5/0.04
    result = relative_economic_value(da([1, 1, 1, 1, 1]), OBS, cost_loss_ratios=ALPHAS)
    check(result, [0, 0, -0.5, -2.5, -12.5])


def test_default_cost_loss_ratios_are_percentiles():
    result = relative_economic_value(FCST, OBS)
    alphas = np.arange(1, 100) / 100
    np.testing.assert_allclose(result["cost_loss_ratio"].values, alphas)
    # obar=0.4, H=1, F=1/3 in the documented equation
    base = np.minimum(alphas, 0.4)
    expected = (base - (1 / 3) * alphas * 0.6 + 0.4 * (1 - alphas) - 0.4) / (base - 0.4 * alphas)
    check(result, expected)


def test_probability_thresholds_table():
    fcst = da([0.1, 0.4, 0.6, 0.9])
    obs = da([0, 1, 0, 1])
    result = relative_economic_value(fcst, obs, cost_loss_ratios=[0.2, 0.8], probability_thresholds=[0.25, 0.75])
    assert set(result.dims) == {"cost_loss_ratio", "probability_threshold"}
    result = result.transpose("cost_loss_ratio", "probability_threshold")
    # obar=0.5. t=0.25: H=1, F=0.5. t=0.75: H=0.5, F=0
    # a=0.2, t=0.25: (0.2-0.05+0.4-0.5)/0.1 = 0.5
    # a=0.2, t=0.75: (0.2-0+0.2-0.5)/0.1 = -1
    # a=0.8, t=0.25: (0.5-0.2+0.1-0.5)/0.1 = -1
    # a=0.8, t=0.75: (0.5-0+0.05-0.5)/0.1 = 0.5
    np.testing.assert_allclose(result.values, [[0.5, -1], [-1, 0.5]], atol=1e-10)
    np.testing.assert_allclose(result["probability_threshold"].values, [0.25, 0.75])


def test_maximum_rev_is_envelope_over_thresholds():
    result = relative_economic_value(
        da([0.1, 0.4, 0.6, 0.9]),
        da([0, 1, 0, 1]),
        cost_loss_ratios=[0.2, 0.8],
        probability_thresholds=[0.25, 0.75],
        generate_maximum_rev=True,
    )
    assert isinstance(result, xr.Dataset)
    # max(0.5, -1) = 0.5 and max(-1, 0.5) = 0.5 (see table test)
    check(result["maximum"], [0.5, 0.5])


def test_documented_maximum_example():
    result = relative_economic_value(
        PROB, OBS, cost_loss_ratios=ALPHAS, probability_thresholds=[0.3, 0.5, 0.7], generate_maximum_rev=True
    )
    # t=0.7 gives [0,1,0,0,1] == obs, a perfect forecast, so maximum = 1
    check(result["maximum"], [1, 1, 1, 1, 1])


def test_equilibrium_point_uses_threshold_equal_to_cost_loss():
    values = [0.3, 0.5, 0.7]
    result = relative_economic_value(
        PROB, OBS, cost_loss_ratios=values, probability_thresholds=values, generate_equilibrium_point_rev=True
    )
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 1
    # t=0.3, a=0.3: H=1, F=1/3 -> 2/3
    # t=0.5, a=0.5: H=1, F=1/3 -> 1/2
    # t=0.7, a=0.7: perfect -> 1
    check(result[list(result.data_vars)[0]], [2 / 3, 1 / 2, 1])


def test_probability_threshold_output_extracts_that_threshold():
    result = relative_economic_value(
        PROB, OBS, cost_loss_ratios=ALPHAS, probability_thresholds=[0.3, 0.7], probability_threshold_outputs=[0.3]
    )
    assert isinstance(result, xr.Dataset)
    assert len(result.data_vars) == 1
    # t=0.3 gives [0,1,1,0,1], the binary case above
    check(result[list(result.data_vars)[0]], BINARY_EXPECTED)


def test_threshold_is_inclusive():
    # 0.5 >= 0.5 is an event, so the binary forecast [1,0] is perfect
    result = relative_economic_value(da([0.5, 0.2]), da([1, 0]), cost_loss_ratios=[0.5], probability_thresholds=[0.5])
    np.testing.assert_allclose(np.ravel(result.values), [1])


@pytest.mark.parametrize("kwargs", [{"preserve_dims": ["station"]}, {"reduce_dims": ["time"]}])
def test_dimension_handling(kwargs):
    fcst = xr.DataArray(np.stack([FCST.values, OBS.values], axis=1), dims=["time", "station"])
    obs = xr.DataArray(np.stack([OBS.values, OBS.values], axis=1), dims=["time", "station"])
    result = relative_economic_value(fcst, obs, cost_loss_ratios=ALPHAS, **kwargs)
    result = result.transpose("station", "cost_loss_ratio")
    # station 0 is the binary case above, station 1 is perfect
    np.testing.assert_allclose(result.values, [BINARY_EXPECTED, [1] * 5], atol=1e-10)


def test_weights_apply_to_rates_and_base_rate():
    result = relative_economic_value(
        da([1, 1, 0, 0]), da([1, 0, 1, 0]), cost_loss_ratios=[0.6], weights=da([3, 1, 1, 1])
    )
    # obar=4/6, H=3/4, F=1/2
    # (0.6 - 0.5*0.6/3 + 0.75*(2/3)*0.4 - 2/3) / (0.6 - 0.4) = (1/30)/0.2 = 1/6
    check(result, [1 / 6])


def test_custom_dimension_names():
    result = relative_economic_value(
        PROB,
        OBS,
        cost_loss_ratios=ALPHAS,
        probability_thresholds=[0.3, 0.7],
        probability_threshold_dim="pt",
        cost_loss_dim="cl",
    )
    assert set(result.dims) == {"pt", "cl"}
    # t=0.3 is the binary case; t=0.7 is perfect
    check(result.sel(pt=0.3, drop=True), BINARY_EXPECTED, dim="cl")
    check(result.sel(pt=0.7, drop=True), [1] * 5, dim="cl")


@pytest.mark.parametrize(
    "fcst, obs, kwargs",
    [
        (PROB, OBS, {}),
        (da([0, 1.2]), da([0, 1]), {"probability_thresholds": [0.5]}),
        (da([0, 1]), da([0, 2]), {}),
        (FCST, OBS, {"cost_loss_ratios": [0.5, 0.3]}),
        (FCST, OBS, {"cost_loss_ratios": [-0.1, 0.3]}),
        (PROB, OBS, {"probability_thresholds": [0.5, 0.5]}),
        (PROB, OBS, {"probability_thresholds": [0.5, 1.1]}),
        (FCST, OBS, {"cost_loss_dim": "time"}),
        (FCST, OBS, {"reduce_dims": ["time"], "preserve_dims": ["time"]}),
        (PROB, OBS, {"probability_thresholds": [0.3], "probability_threshold_outputs": [0.5]}),
        (
            PROB,
            OBS,
            {"cost_loss_ratios": [0.2], "probability_thresholds": [0.3], "generate_equilibrium_point_rev": True},
        ),
    ],
)
def test_invalid_arguments_raise(fcst, obs, kwargs):
    with pytest.raises(ValueError):
        relative_economic_value(fcst, obs, **kwargs)


# NOT SETTLED: a NaN in fcst or obs has no documented treatment; should that pair be dropped from H, F and the base rate together, should the result be NaN, or should an error be raised?
