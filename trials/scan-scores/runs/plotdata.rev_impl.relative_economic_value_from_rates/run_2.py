import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value_from_rates as rev_rates

DIM = "cost_loss_ratio"


def test_documented_example_matches_equation():
    pod = xr.DataArray([0.8, 0.6, 0.4], dims=["threshold"])
    pofd = xr.DataArray([0.2, 0.1, 0.05], dims=["threshold"])
    result = rev_rates(pod, pofd, xr.DataArray(0.3), [0.1, 0.3, 0.5, 0.7, 0.9])
    expected = np.array(
        [
            # alpha=0.1, denom=0.1-0.03=0.07; numerators 0.1-F*0.07+H*0.27-0.3
            [0.002 / 0.07, -0.045 / 0.07, -0.0955 / 0.07],
            # alpha=0.3, denom=0.3-0.09=0.21; numerators 0.3-F*0.21+H*0.21-0.3
            [0.126 / 0.21, 0.105 / 0.21, 0.0735 / 0.21],
            # alpha=0.5, denom=0.3-0.15=0.15; numerators 0.3-F*0.35+H*0.15-0.3
            [0.05 / 0.15, 0.055 / 0.15, 0.0425 / 0.15],
            # alpha=0.7, denom=0.3-0.21=0.09; numerators 0.3-F*0.49+H*0.09-0.3
            [-0.026 / 0.09, 0.005 / 0.09, 0.0115 / 0.09],
            # alpha=0.9, denom=0.3-0.27=0.03; numerators 0.3-F*0.63+H*0.03-0.3
            [-0.102 / 0.03, -0.045 / 0.03, -0.0195 / 0.03],
        ]
    )
    assert isinstance(result, xr.DataArray)
    assert result.dims == (DIM, "threshold")
    np.testing.assert_allclose(result.values, expected)
    np.testing.assert_allclose(result[DIM].values, [0.1, 0.3, 0.5, 0.7, 0.9])


def test_perfect_forecast_has_value_one():
    base_rate = xr.DataArray([0.1, 0.5, 0.8], dims=["station"])
    pod = xr.DataArray(1.0)
    pofd = xr.DataArray(0.0)
    result = rev_rates(pod, pofd, base_rate, [0.05, 0.3, 0.5, 0.95])
    # numerator = min(a,o) + o(1-a) - o = min(a,o) - a*o = denominator
    np.testing.assert_allclose(result.transpose(DIM, "station").values, np.ones((4, 3)))


def test_always_forecasting_the_event():
    result = rev_rates(xr.DataArray(1.0), xr.DataArray(1.0), xr.DataArray(0.3), [0.1, 0.6])
    # alpha=0.1: numerator = min(a,o) - a = 0.1-0.1 = 0
    # alpha=0.6: (0.3-0.6)/(0.3-0.18) = -0.3/0.12 = -2.5
    np.testing.assert_allclose(result.values, [0.0, -2.5], atol=1e-12)


def test_never_forecasting_the_event():
    result = rev_rates(xr.DataArray(0.0), xr.DataArray(0.0), xr.DataArray(0.3), [0.1, 0.6])
    # alpha=0.1: (0.1-0.3)/(0.1-0.03) = -0.2/0.07
    # alpha=0.6: numerator = min(a,o) - o = 0.3-0.3 = 0
    np.testing.assert_allclose(result.values, [-0.2 / 0.07, 0.0], atol=1e-12)


def test_value_at_cost_loss_equal_to_base_rate_is_pod_minus_pofd():
    result = rev_rates(xr.DataArray(0.75), xr.DataArray(0.15), xr.DataArray(0.4), [0.4])
    # at alpha=o the equation reduces to H-F = 0.75-0.15 = 0.6
    np.testing.assert_allclose(result.values, [0.6])


def test_broadcasts_over_base_rate_dimension():
    pod = xr.DataArray([0.7], dims=["threshold"])
    pofd = xr.DataArray([0.2], dims=["threshold"])
    base_rate = xr.DataArray([0.2, 0.5], dims=["station"], coords={"station": [10, 20]})
    result = rev_rates(pod, pofd, base_rate, [0.2, 0.4])
    assert set(result.dims) == {DIM, "threshold", "station"}
    expected = np.array(
        [
            # alpha=0.2: o=0.2 -> 0.08/0.16; o=0.5 -> -0.04/0.1
            [0.5, -0.4],
            # alpha=0.4: o=0.2 -> 0.02/0.12; o=0.5 -> 0.07/0.2
            [1 / 6, 0.35],
        ]
    )
    actual = result.isel(threshold=0).transpose(DIM, "station")
    np.testing.assert_allclose(actual.values, expected)
    np.testing.assert_array_equal(result["station"].values, [10, 20])


def test_single_float_cost_loss_ratio_adds_length_one_dimension():
    result = rev_rates(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), 0.5)
    assert result.dims == (DIM,)
    np.testing.assert_allclose(result[DIM].values, [0.5])
    # (0.3 - 0.2*0.5*0.7 + 0.8*0.3*0.5 - 0.3)/(0.3-0.15) = 0.05/0.15
    np.testing.assert_allclose(result.values, [1 / 3])


def test_custom_cost_loss_dimension_name():
    result = rev_rates(
        xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), [0.3, 0.7], cost_loss_dim="alpha"
    )
    assert result.dims == ("alpha",)
    np.testing.assert_allclose(result["alpha"].values, [0.3, 0.7])
    # 0.126/0.21 = 0.6; -0.026/0.09
    np.testing.assert_allclose(result.values, [0.6, -0.026 / 0.09])


def test_dataset_inputs_return_dataset():
    pod = xr.Dataset({"a": xr.DataArray(0.8), "b": xr.DataArray(0.6)})
    pofd = xr.Dataset({"a": xr.DataArray(0.2), "b": xr.DataArray(0.1)})
    result = rev_rates(pod, pofd, xr.DataArray(0.3), [0.3, 0.5])
    assert isinstance(result, xr.Dataset)
    # a: 0.126/0.21, 0.05/0.15
    np.testing.assert_allclose(result["a"].values, [0.6, 1 / 3])
    # b: 0.105/0.21, 0.055/0.15
    np.testing.assert_allclose(result["b"].values, [0.5, 11 / 30])


@pytest.mark.parametrize(
    "ratios",
    [
        [0.5, 0.3],
        [0.3, 0.3],
        [-0.1, 0.5],
        [0.5, 1.1],
        [[0.1, 0.2], [0.3, 0.4]],
    ],
)
def test_invalid_cost_loss_ratios_raise_value_error(ratios):
    with pytest.raises(ValueError):
        rev_rates(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), ratios)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_existing_cost_loss_dimension_raises_value_error(position):
    args = [xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3)]
    args[position] = args[position].expand_dims(DIM)
    with pytest.raises(ValueError):
        rev_rates(*args, [0.5])


def test_mixed_dataarray_and_dataset_raises_type_error():
    pod = xr.DataArray(0.8)
    pofd = xr.Dataset({"a": xr.DataArray(0.2)})
    with pytest.raises(TypeError):
        rev_rates(pod, pofd, xr.DataArray(0.3), [0.5])
