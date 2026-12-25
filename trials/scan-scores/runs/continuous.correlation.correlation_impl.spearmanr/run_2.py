import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import spearmanr


def _series(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"], coords={"x": np.arange(len(values))})


def _example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], dims=["time", "location"], coords=coords)
    obs = xr.DataArray([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]], dims=["time", "location"], coords=coords)
    return fcst, obs


def test_documented_example_reduce_dims():
    fcst, obs = _example()
    result = spearmanr(fcst, obs, reduce_dims="location")
    # time 1: ranks [2,3,1] and [1,3,2], sum d^2 = 2, 1 - 6*2/(3*8) = 0.5
    # time 2: ranks [1,3,2] and [1,3,2], sum d^2 = 0, result 1
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.5, 1.0])
    np.testing.assert_array_equal(result["time"].values, [1, 2])


def test_preserve_dims():
    fcst, obs = _example()
    result = spearmanr(fcst, obs, preserve_dims="time")
    # Same groups as reducing over location: [0.5, 1]
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.5, 1.0])


def test_default_reduces_all_dims():
    fcst, obs = _example()
    result = spearmanr(fcst, obs)
    # ranks fcst [2,6,1,3,5,4], obs [1,6,2,3,5,4], sum d^2 = 2
    # 1 - 6*2/(6*35) = 33/35
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 33 / 35)


@pytest.mark.parametrize(
    "obs_values, expected",
    [
        ([1, 8, 27, 64, 125], 1.0),  # identical ranks, so rho = 1
        ([125, 64, 27, 8, 1], -1.0),  # reversed ranks, so rho = -1
    ],
)
def test_monotonic_nonlinear_relationship(obs_values, expected):
    result = spearmanr(_series([1, 2, 3, 4, 5]), _series(obs_values))
    np.testing.assert_allclose(result.values, expected)


def test_partial_agreement():
    result = spearmanr(_series([10, 20, 30, 40, 50]), _series([2, 1, 4, 3, 5]))
    # d = [-1,1,-1,1,0], sum d^2 = 4, 1 - 6*4/(5*24) = 0.8
    np.testing.assert_allclose(result.values, 0.8)


def test_outlier_only_affects_rank():
    result = spearmanr(_series([1, 2, 3, 4, 1000]), _series([1, 3, 2, 4, 5]))
    # d = [0,-1,1,0,0], sum d^2 = 2, 1 - 6*2/(5*24) = 0.9
    np.testing.assert_allclose(result.values, 0.9)


def test_ties_use_average_ranks():
    result = spearmanr(_series([1, 2, 2, 3]), _series([1, 2, 3, 4]))
    # Standard Spearman mid-ranks: [1,2.5,2.5,4] and [1,2,3,4]
    # centred: [-1.5,0,0,1.5] and [-1.5,-0.5,0.5,1.5]
    # rho = 4.5 / sqrt(4.5 * 5) = sqrt(0.9)
    np.testing.assert_allclose(result.values, np.sqrt(0.9))


def test_nans_are_matched_before_ranking():
    fcst = _series([1, np.nan, 3, 4, 5, 2])
    obs = _series([2, 100, 3, 5, 4, np.nan])
    result = spearmanr(fcst, obs)
    # valid pairs: fcst [1,3,4,5], obs [2,3,5,4]
    # ranks [1,2,3,4] and [1,2,4,3], sum d^2 = 2, 1 - 6*2/(4*15) = 0.8
    np.testing.assert_allclose(result.values, 0.8)


def test_symmetry():
    fcst, obs = _example()
    # Pearson correlation of ranks is symmetric: both orders give 33/35
    np.testing.assert_allclose(spearmanr(obs, fcst).values, 33 / 35)


def test_dataset_inputs():
    fcst, obs = _example()
    result = spearmanr(
        xr.Dataset({"a": fcst, "b": fcst}),
        xr.Dataset({"a": obs, "b": -obs}),
        reduce_dims="location",
    )
    # a: [0.5, 1] as in the documented example; negating obs negates rho
    assert isinstance(result, xr.Dataset)
    np.testing.assert_allclose(result["a"].values, [0.5, 1.0])
    np.testing.assert_allclose(result["b"].values, [-0.5, -1.0])


def test_non_xarray_input_raises_type_error():
    with pytest.raises(TypeError):
        spearmanr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))


def test_datasets_with_different_variables_raise_value_error():
    fcst, obs = _example()
    with pytest.raises(ValueError):
        spearmanr(xr.Dataset({"a": fcst}), xr.Dataset({"b": obs}))


# LOOKS WRONG: "Raises ValueError if a user tries to preserve all dimensions" contradicts "'all' will allow all dimensions to be preserved", so I would expect only one of these (a correlation over single points is undefined, which favours raising).
