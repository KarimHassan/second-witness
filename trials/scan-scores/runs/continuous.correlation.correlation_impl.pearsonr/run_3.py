import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import pearsonr


def _line(values):
    return xr.DataArray(np.array(values, dtype=float), dims=["x"], coords={"x": np.arange(len(values))})


def _example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], dims=["time", "location"], coords=coords)
    obs = xr.DataArray([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]], dims=["time", "location"], coords=coords)
    return fcst, obs


# time=1: Sxy = 133.66 - 10.1*10.1/3 = 99.656667
#         Sxx = 100.01 - 102.01/3 = 66.006667; Syy = 191.13 - 102.01/3 = 157.126667
ROW_1 = 99.65666666666667 / np.sqrt(66.00666666666667 * 157.12666666666667)  # 0.97856
# time=2: Sxy = 101.83 - 14*15.1/3 = 31.363333
#         Sxx = 92.82 - 196/3 = 27.486667; Syy = 124.45 - 228.01/3 = 48.446667
ROW_2 = 31.363333333333333 / np.sqrt(27.486666666666667 * 48.446666666666667)  # 0.85947


def test_hand_computed_value():
    # means 3, 3; dx = [-2,-1,0,1,2]; dy = [-1,-2,1,0,2]
    # r = (2+2+0+0+4) / sqrt(10*10) = 0.8
    result = pearsonr(_line([1, 2, 3, 4, 5]), _line([2, 1, 4, 3, 5]))
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.8)


def test_perfect_positive_linear_relation():
    # y = 3x + 7, so r = +1
    result = pearsonr(_line([1, 2, 4, 8]), _line([10, 13, 19, 31]))
    np.testing.assert_allclose(result.values, 1.0)


def test_perfect_negative_linear_relation():
    # y = -2x + 1, so r = -1
    result = pearsonr(_line([1, 2, 4, 8]), _line([-1, -3, -7, -15]))
    np.testing.assert_allclose(result.values, -1.0)


def test_uncorrelated_data():
    # dx = [-1,0,1]; dy = [1/3,-2/3,1/3]; Sxy = -1/3 + 0 + 1/3 = 0
    result = pearsonr(_line([1, 2, 3]), _line([1, 0, 1]))
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_symmetric_in_arguments():
    # the equation is unchanged when x and y are swapped; r = 0.8 as above
    x, y = _line([1, 2, 3, 4, 5]), _line([2, 1, 4, 3, 5])
    np.testing.assert_allclose(pearsonr(x, y).values, 0.8)
    np.testing.assert_allclose(pearsonr(y, x).values, 0.8)


def test_invariant_to_offset_and_positive_scale():
    # centring removes offsets and positive scales cancel, so r stays 0.8
    x, y = _line([1, 2, 3, 4, 5]), _line([2, 1, 4, 3, 5])
    np.testing.assert_allclose(pearsonr(10 * x + 100, 0.5 * y - 40).values, 0.8)


def test_default_reduces_all_dimensions():
    # x = [1,2,3,4], y = [1,3,2,4], means 2.5
    # Sxy = 2.25 - 0.25 - 0.25 + 2.25 = 4; Sxx = Syy = 5; r = 4/5
    fcst = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=["a", "b"])
    obs = xr.DataArray([[1.0, 3.0], [2.0, 4.0]], dims=["a", "b"])
    result = pearsonr(fcst, obs)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, 0.8)


def test_reduce_dims_documented_example():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, reduce_dims="location")
    assert result.dims == ("time",)
    np.testing.assert_array_equal(result["time"].values, [1, 2])
    np.testing.assert_allclose(result.values, [ROW_1, ROW_2])


def test_preserve_dims():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, preserve_dims="time")
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [ROW_1, ROW_2])


def test_reduce_other_dimension():
    # with two points per location, r is the sign of dx*dy
    # A: x 0.1->0.4, y -3.4->0.4 (+1); B: x 10->7.1, y 13.4->10.2 (+1)
    # C: x 0->6.5, y 0.1->4.5 (+1)
    fcst, obs = _example()
    result = pearsonr(fcst, obs, reduce_dims="time")
    assert result.dims == ("location",)
    np.testing.assert_allclose(result.values, [1.0, 1.0, 1.0])


def test_dataset_inputs_computed_per_variable():
    # a: r = 0.8 as above; b: obs negated, so r = -0.8
    x, y = _line([1, 2, 3, 4, 5]), _line([2, 1, 4, 3, 5])
    result = pearsonr(xr.Dataset({"a": x, "b": x}), xr.Dataset({"a": y, "b": -y}))
    np.testing.assert_allclose(result["a"].values, 0.8)
    np.testing.assert_allclose(result["b"].values, -0.8)


def test_mismatched_dataset_variables_raise_value_error():
    x = _line([1, 2, 3])
    with pytest.raises(ValueError):
        pearsonr(xr.Dataset({"a": x}), xr.Dataset({"b": x}))


def test_non_xarray_input_raises_type_error():
    with pytest.raises(TypeError):
        pearsonr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))


# LOOKS WRONG: `preserve_dims` says 'all' is allowed and returns a result shaped like the forecast, but Raises says preserving all dimensions raises ValueError; I expect only the latter, since a correlation of a single pair is undefined.
# LOOKS WRONG: `preserve_dims` says "the errors will be the absolute error at each point", but this function computes a correlation coefficient, not an absolute error; the text appears copied from an error metric.

# NOT SETTLED: a NaN in only some positions of fcst or obs could give NaN or be dropped pairwise before computing the means and sums; which should pearsonr do?
