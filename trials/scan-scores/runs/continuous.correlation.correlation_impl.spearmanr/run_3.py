import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import spearmanr


def _da(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"])


def _grid(values):
    return xr.DataArray(
        np.array(values, dtype=float),
        dims=["time", "location"],
        coords={"time": [1, 2], "location": ["A", "B", "C"]},
    )


def test_documented_example():
    fcst = _grid([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]])
    obs = _grid([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]])
    result = spearmanr(fcst, obs, reduce_dims="location")
    # time 1: ranks [2,3,1] and [1,3,2], sum d^2 = 2, 1 - 6*2/(3*8) = 0.5
    # time 2: ranks [1,3,2] and [1,3,2], sum d^2 = 0, result = 1
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.5, 1.0])


def test_uses_ranks_not_raw_values():
    result = spearmanr(_da([10, 20, 30, 40, 50]), _da([2, 1, 4, 3, 100]))
    # ranks [1,2,3,4,5] and [2,1,4,3,5], sum d^2 = 4
    # 1 - 6*4/(5*24) = 0.8
    np.testing.assert_allclose(result.values, 0.8)


def test_monotonic_increasing_nonlinear_is_one():
    result = spearmanr(_da([1, 2, 3, 4, 5]), _da([1, 8, 27, 64, 1000]))
    # identical ranks, so correlation = 1
    np.testing.assert_allclose(result.values, 1.0)


def test_monotonic_decreasing_is_minus_one():
    result = spearmanr(_da([1, 2, 3, 4, 5]), _da([100, 50, 20, 5, -7]))
    # ranks are exactly reversed, so correlation = -1
    np.testing.assert_allclose(result.values, -1.0)


def test_ties_receive_average_rank():
    result = spearmanr(_da([1, 2, 2, 3]), _da([1, 2, 3, 4]))
    # ranks [1,2.5,2.5,4] and [1,2,3,4]
    # deviations [-1.5,0,0,1.5] and [-1.5,-0.5,0.5,1.5]
    # r = 4.5 / sqrt(4.5*5) = sqrt(0.9)
    np.testing.assert_allclose(result.values, np.sqrt(0.9))


def test_nans_are_matched_before_ranking():
    fcst = _da([1, np.nan, 3, 4, 5])
    obs = _da([2, 100, 1, np.nan, 3])
    result = spearmanr(fcst, obs)
    # valid pairs: (1,2), (3,1), (5,3)
    # ranks [1,2,3] and [2,1,3], sum d^2 = 2, 1 - 6*2/(3*8) = 0.5
    np.testing.assert_allclose(result.values, 0.5)


@pytest.mark.parametrize("kwargs", [{}, {"reduce_dims": ["time", "location"]}])
def test_multiple_dims_are_ranked_jointly(kwargs):
    fcst = _grid([[1, 2, 3], [4, 5, 6]])
    obs = _grid([[2, 1, 3], [6, 5, 4]])
    result = spearmanr(fcst, obs, **kwargs)
    # ranks [1,2,3,4,5,6] and [2,1,3,6,5,4], d^2 = 1+1+0+4+0+4 = 10
    # 1 - 6*10/(6*35) = 5/7
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 5 / 7)


def test_preserve_dims():
    fcst = _grid([[1, 2, 3], [4, 5, 6]])
    obs = _grid([[2, 1, 3], [6, 5, 4]])
    result = spearmanr(fcst, obs, preserve_dims="time")
    # time 1: ranks [1,2,3] and [2,1,3], 1 - 6*2/24 = 0.5
    # time 2: ranks [1,2,3] and [3,2,1], 1 - 6*8/24 = -1
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [0.5, -1.0])


def test_dataset_variables_are_computed_separately():
    fcst = xr.Dataset({"a": _da([1, 2, 3]), "b": _da([1, 2, 3])})
    obs = xr.Dataset({"a": _da([2, 1, 3]), "b": _da([9, 5, 1])})
    result = spearmanr(fcst, obs)
    # a: sum d^2 = 2, 1 - 12/24 = 0.5
    np.testing.assert_allclose(result["a"].values, 0.5)
    # b: ranks exactly reversed = -1
    np.testing.assert_allclose(result["b"].values, -1.0)


def test_non_xarray_input_raises_type_error():
    with pytest.raises(TypeError):
        spearmanr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))


def test_datasets_with_different_variables_raise_value_error():
    fcst = xr.Dataset({"a": _da([1, 2, 3])})
    obs = xr.Dataset({"b": _da([1, 3, 2])})
    with pytest.raises(ValueError):
        spearmanr(fcst, obs)


# LOOKS WRONG: preserve_dims says 'all' allows all dimensions to be preserved, but Raises says preserving all dimensions raises ValueError; I would expect the ValueError only, since a correlation over single points is undefined.
