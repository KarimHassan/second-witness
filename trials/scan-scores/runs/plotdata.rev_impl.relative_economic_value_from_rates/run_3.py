import numpy as np
import pytest
import xarray as xr

from scores.plotdata.rev_impl import relative_economic_value_from_rates as rev


def _assert_values(result, expected, dims):
    assert set(result.dims) == set(dims)
    np.testing.assert_allclose(
        result.transpose(*dims).values, np.array(expected), rtol=1e-10, atol=1e-12
    )


def test_documented_example_table():
    pod = xr.DataArray([0.8, 0.6, 0.4], dims=["threshold"])
    pofd = xr.DataArray([0.2, 0.1, 0.05], dims=["threshold"])
    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    result = rev(pod, pofd, xr.DataArray(0.3), alphas)
    expected = [
        # den=0.1-0.03=0.07; num=0.1-0.07F+0.27H-0.3
        [0.002 / 0.07, -0.045 / 0.07, -0.0955 / 0.07],
        # den=0.3-0.09=0.21; num=0.21(H-F)
        [0.126 / 0.21, 0.105 / 0.21, 0.0735 / 0.21],
        # den=0.3-0.15=0.15; num=0.15H-0.35F
        [0.05 / 0.15, 0.055 / 0.15, 0.0425 / 0.15],
        # den=0.3-0.21=0.09; num=0.09H-0.49F
        [-0.026 / 0.09, 0.005 / 0.09, 0.0115 / 0.09],
        # den=0.3-0.27=0.03; num=0.03H-0.63F
        [-0.102 / 0.03, -0.045 / 0.03, -0.0195 / 0.03],
    ]
    _assert_values(result, expected, ["cost_loss_ratio", "threshold"])
    np.testing.assert_allclose(result["cost_loss_ratio"].values, alphas)


@pytest.mark.parametrize("base_rate", [0.05, 0.3, 0.5, 0.95])
def test_perfect_forecast_has_value_one(base_rate):
    alphas = [0.01, 0.25, 0.5, 0.75, 0.99]
    result = rev(xr.DataArray(1.0), xr.DataArray(0.0), xr.DataArray(base_rate), alphas)
    # H=1, F=0: num=min(a,o)+o(1-a)-o=min(a,o)-oa=den
    _assert_values(result, [1.0] * 5, ["cost_loss_ratio"])


def test_never_forecasting_the_event():
    result = rev(xr.DataArray(0.0), xr.DataArray(0.0), xr.DataArray(0.4), [0.2, 0.4, 0.8])
    expected = [
        -1.5,  # (0.2-0.4)/(0.2-0.08) = -0.2/0.12 = -5/3
        0.0,  # (0.4-0.4)/(0.4-0.16) = 0
        0.0,  # (0.4-0.4)/(0.4-0.32) = 0
    ]
    expected[0] = -0.2 / 0.12  # -5/3
    _assert_values(result, expected, ["cost_loss_ratio"])


def test_always_forecasting_the_event():
    result = rev(xr.DataArray(1.0), xr.DataArray(1.0), xr.DataArray(0.4), [0.2, 0.4, 0.8])
    expected = [
        0.0,  # num=0.2-0.2*0.6+0.4*0.8-0.4=0
        0.0,  # num=0.4-0.4*0.6+0.4*0.6-0.4=0
        -0.4 / 0.08,  # num=0.4-0.8*0.6+0.4*0.2-0.4=-0.4; den=0.4-0.32=0.08
    ]
    _assert_values(result, expected, ["cost_loss_ratio"])


@pytest.mark.parametrize("base_rate", [0.1, 0.5, 0.8])
def test_value_at_cost_loss_equal_to_base_rate(base_rate):
    result = rev(
        xr.DataArray(0.7), xr.DataArray(0.2), xr.DataArray(base_rate), [base_rate]
    )
    # a=o: num=o(1-o)(H-F), den=o(1-o), so REV=0.7-0.2=0.5
    _assert_values(result, [0.5], ["cost_loss_ratio"])


def test_single_float_cost_loss_ratio():
    result = rev(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), 0.5)
    # num=0.3-0.2*0.5*0.7+0.8*0.3*0.5-0.3=0.05; den=0.3-0.15=0.15
    _assert_values(result, [1 / 3], ["cost_loss_ratio"])
    np.testing.assert_allclose(result["cost_loss_ratio"].values, [0.5])


def test_custom_cost_loss_dim_name():
    result = rev(
        xr.DataArray(0.8),
        xr.DataArray(0.2),
        xr.DataArray(0.3),
        [0.3, 0.5],
        cost_loss_dim="alpha",
    )
    # a=0.3: H-F=0.6; a=0.5: 0.05/0.15=1/3
    _assert_values(result, [0.6, 1 / 3], ["alpha"])
    np.testing.assert_allclose(result["alpha"].values, [0.3, 0.5])


def test_inputs_broadcast_by_dimension_name():
    pod = xr.DataArray([0.8, 0.6], dims=["a"], coords={"a": [10, 20]})
    pofd = xr.DataArray([0.2, 0.1], dims=["b"], coords={"b": [1, 2]})
    base_rate = xr.DataArray([0.3, 0.5], dims=["c"], coords={"c": [5, 6]})
    result = rev(pod, pofd, base_rate, [0.5])
    # o=0.3: num=0.15H-0.35F, den=0.15
    # o=0.5: num=0.25(H-F), den=0.25, so REV=H-F
    expected = [
        [
            # H=0.8, F=0.2: (0.05/0.15, 0.6)
            [[0.05 / 0.15, 0.6],
             # H=0.8, F=0.1: (0.085/0.15, 0.7)
             [0.085 / 0.15, 0.7]],
            # H=0.6, F=0.2: (0.02/0.15, 0.4)
            [[0.02 / 0.15, 0.4],
             # H=0.6, F=0.1: (0.055/0.15, 0.5)
             [0.055 / 0.15, 0.5]],
        ]
    ]
    _assert_values(result, expected, ["cost_loss_ratio", "a", "b", "c"])
    np.testing.assert_array_equal(result["a"].values, [10, 20])
    np.testing.assert_array_equal(result["c"].values, [5, 6])


def test_dataset_inputs_give_dataset_per_variable():
    pod = xr.Dataset({"x": ("t", [0.8, 0.6]), "y": ("t", [1.0, 0.0])})
    pofd = xr.Dataset({"x": ("t", [0.2, 0.1]), "y": ("t", [0.0, 0.0])})
    result = rev(pod, pofd, xr.DataArray(0.3), [0.5])
    assert isinstance(result, xr.Dataset)
    # num=0.15H-0.35F, den=0.15
    _assert_values(result["x"], [[0.05 / 0.15, 0.055 / 0.15]], ["cost_loss_ratio", "t"])
    # perfect gives 1; H=F=0 with a>o gives 0
    _assert_values(result["y"], [[1.0, 0.0]], ["cost_loss_ratio", "t"])


def test_inputs_are_not_modified():
    pod = xr.DataArray([0.8, 0.6], dims=["t"])
    pofd = xr.DataArray([0.2, 0.1], dims=["t"])
    base_rate = xr.DataArray(0.3)
    originals = [pod.copy(deep=True), pofd.copy(deep=True), base_rate.copy(deep=True)]
    rev(pod, pofd, base_rate, [0.2, 0.5])
    for actual, original in zip([pod, pofd, base_rate], originals):
        xr.testing.assert_identical(actual, original)


@pytest.mark.parametrize(
    "ratios",
    [[0.5, 0.3], [0.3, 0.3], [-0.1, 0.5], [0.5, 1.1], [[0.1, 0.2], [0.3, 0.4]]],
)
def test_invalid_cost_loss_ratios_raise(ratios):
    with pytest.raises(ValueError):
        rev(xr.DataArray(0.8), xr.DataArray(0.2), xr.DataArray(0.3), ratios)


@pytest.mark.parametrize("which", ["pod", "pofd", "base_rate"])
def test_existing_cost_loss_dimension_raises(which):
    inputs = {
        "pod": xr.DataArray(0.8),
        "pofd": xr.DataArray(0.2),
        "base_rate": xr.DataArray(0.3),
    }
    inputs[which] = inputs[which].expand_dims("cost_loss_ratio")
    with pytest.raises(ValueError):
        rev(inputs["pod"], inputs["pofd"], inputs["base_rate"], [0.5])


def test_mixed_dataarray_and_dataset_raises():
    data_array = xr.DataArray(0.5)
    dataset = xr.Dataset({"x": xr.DataArray(0.5)})
    with pytest.raises(TypeError):
        rev(data_array, dataset, xr.DataArray(0.3), [0.5])
    with pytest.raises(TypeError):
        rev(dataset, data_array, xr.DataArray(0.3), [0.5])

# LOOKS WRONG: Raises says a ValueError occurs if a 'cost_loss_ratio' dimension exists, but the cost_loss_dim argument is configurable; I would expect it to refer to the dimension named by cost_loss_dim, as the argument description implies.
