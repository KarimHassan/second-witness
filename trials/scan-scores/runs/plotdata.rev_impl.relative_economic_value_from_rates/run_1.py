import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value_from_rates as rev

# REV = (min(a,o) - F*a*(1-o) + H*o*(1-a) - o) / (min(a,o) - o*a)


def test_documented_example_values_and_coords():
    pod = xr.DataArray([0.8, 0.6, 0.4], dims=["threshold"])
    pofd = xr.DataArray([0.2, 0.1, 0.05], dims=["threshold"])
    ratios = [0.1, 0.3, 0.5, 0.7, 0.9]
    result = rev(pod, pofd, xr.DataArray(0.3), ratios)
    expected = np.array(
        [
            # a=0.1, denom=0.1-0.03=0.07
            [0.002 / 0.07, -0.045 / 0.07, -0.0955 / 0.07],
            # a=0.3, denom=0.3-0.09=0.21
            [0.126 / 0.21, 0.105 / 0.21, 0.0735 / 0.21],
            # a=0.5, denom=0.3-0.15=0.15
            [0.05 / 0.15, 0.055 / 0.15, 0.0425 / 0.15],
            # a=0.7, denom=0.3-0.21=0.09
            [-0.026 / 0.09, 0.005 / 0.09, 0.0115 / 0.09],
            # a=0.9, denom=0.3-0.27=0.03
            [-0.102 / 0.03, -0.045 / 0.03, -0.0195 / 0.03],
        ]
    )
    assert isinstance(result, xr.DataArray)
    assert set(result.dims) == {"cost_loss_ratio", "threshold"}
    np.testing.assert_allclose(result.transpose("cost_loss_ratio", "threshold").values, expected)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, ratios)


@pytest.mark.parametrize("base_rate", [0.1, 0.5, 0.8])
def test_perfect_forecast_is_one(base_rate):
    # H=1, F=0: numerator = min(a,o) + o*(1-a) - o = min(a,o) - o*a = denominator
    result = rev(xr.DataArray(1.0), xr.DataArray(0.0), xr.DataArray(base_rate), [0.2, 0.5, 0.9])
    np.testing.assert_allclose(result.values, [1.0, 1.0, 1.0])


def test_always_protect():
    # H=1, F=1, o=0.4: numerator = min(a,o) - a*0.6 + 0.4*(1-a) - 0.4 = min(a,o) - a
    # a=0.2: (0.2-0.2)/(0.2-0.08) = 0
    # a=0.7: (0.4-0.7)/(0.4-0.28) = -2.5
    result = rev(xr.DataArray(1.0), xr.DataArray(1.0), xr.DataArray(0.4), [0.2, 0.7])
    np.testing.assert_allclose(result.values, [0.0, -2.5], atol=1e-12)


def test_never_protect():
    # H=0, F=0, o=0.4: numerator = min(a,o) - o
    # a=0.2: (0.2-0.4)/(0.2-0.08) = -5/3
    # a=0.7: (0.4-0.4)/(0.4-0.28) = 0
    result = rev(xr.DataArray(0.0), xr.DataArray(0.0), xr.DataArray(0.4), [0.2, 0.7])
    np.testing.assert_allclose(result.values, [-5 / 3, 0.0], atol=1e-12)


def test_cost_loss_ratio_equal_to_base_rate():
    # a=o=0.25, H=0.7, F=0.2: REV = H - F = 0.5
    # numerator = 0.25 - 0.0375 + 0.13125 - 0.25 = 0.09375; denom = 0.1875
    result = rev(xr.DataArray(0.7), xr.DataArray(0.2), xr.DataArray(0.25), [0.25])
    np.testing.assert_allclose(result.values, [0.5])


def test_single_float_ratio_gives_length_one_dimension():
    # a=0.5, o=0.3, H=0.8, F=0.2: (0.3-0.07+0.12-0.3)/0.15 = 1/3
    result = rev(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), 0.5)
    assert result.dims == ("cost_loss_ratio",)
    np.testing.assert_allclose(result["cost_loss_ratio"].values, [0.5])
    np.testing.assert_allclose(result.values, [1 / 3])


def test_custom_cost_loss_dim_name():
    # same case as above: 1/3
    result = rev(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), [0.5], cost_loss_dim="alpha")
    assert result.dims == ("alpha",)
    np.testing.assert_allclose(result["alpha"].values, [0.5])
    np.testing.assert_allclose(result.values, [1 / 3])


def test_inputs_broadcast_by_dimension_name():
    pod = xr.DataArray([0.8, 0.6], dims=["threshold"], coords={"threshold": [1, 2]})
    pofd = xr.DataArray([0.2, 0.1], dims=["threshold"], coords={"threshold": [1, 2]})
    base_rate = xr.DataArray([0.3, 0.6], dims=["station"], coords={"station": [10, 20]})
    result = rev(pod, pofd, base_rate, [0.5])
    expected = np.array(
        [
            # o=0.3, denom=0.15: (0.3-0.07+0.12-0.3)/0.15, (0.3-0.035+0.09-0.3)/0.15
            [0.05 / 0.15, 0.055 / 0.15],
            # o=0.6, denom=0.5-0.3=0.2: (0.5-0.04+0.24-0.6)/0.2, (0.5-0.02+0.18-0.6)/0.2
            [0.1 / 0.2, 0.06 / 0.2],
        ]
    )
    assert set(result.dims) == {"cost_loss_ratio", "station", "threshold"}
    actual = result.sel(cost_loss_ratio=0.5).transpose("station", "threshold")
    np.testing.assert_allclose(actual.values, expected)


def test_nan_input_propagates_only_to_its_position():
    pod = xr.DataArray([np.nan, 0.8], dims=["x"])
    pofd = xr.DataArray([0.2, 0.2], dims=["x"])
    result = rev(pod, pofd, xr.DataArray(0.3), [0.5])
    values = result.sel(cost_loss_ratio=0.5).values
    assert np.isnan(values[0])
    # (0.3-0.07+0.12-0.3)/0.15 = 1/3
    np.testing.assert_allclose(values[1], 1 / 3)


def test_dataset_inputs_return_dataset():
    pod = xr.Dataset({"a": xr.DataArray(0.8), "b": xr.DataArray(0.6)})
    pofd = xr.Dataset({"a": xr.DataArray(0.2), "b": xr.DataArray(0.1)})
    result = rev(pod, pofd, xr.DataArray(0.3), [0.5])
    assert isinstance(result, xr.Dataset)
    # a: 0.05/0.15; b: (0.3-0.035+0.09-0.3)/0.15 = 0.055/0.15
    np.testing.assert_allclose(result["a"].values, [0.05 / 0.15])
    np.testing.assert_allclose(result["b"].values, [0.055 / 0.15])


@pytest.mark.parametrize(
    "ratios",
    [[0.5, 0.2], [0.2, 0.2], [-0.1, 0.5], [0.5, 1.1], [[0.1, 0.2], [0.3, 0.4]]],
)
def test_invalid_cost_loss_ratios_raise(ratios):
    with pytest.raises(ValueError):
        rev(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), ratios)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("name", ["cost_loss_ratio", "alpha"])
def test_existing_cost_loss_dimension_raises(position, name):
    args = [xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3)]
    args[position] = args[position].expand_dims(name)
    with pytest.raises(ValueError):
        rev(*args, [0.5], cost_loss_dim=name)


def test_mixed_dataarray_and_dataset_raises():
    with pytest.raises(TypeError):
        rev(xr.DataArray(0.8), xr.Dataset({"a": xr.DataArray(0.2)}), xr.DataArray(0.3), [0.5])


# LOOKS WRONG: Raises and Returns name the dimension 'cost_loss_ratio', but it should be the value of cost_loss_dim, because Args makes the output dimension name configurable.
