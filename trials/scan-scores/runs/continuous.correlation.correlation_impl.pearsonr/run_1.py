import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import pearsonr


def _vec(values, dim="x"):
    return xr.DataArray(np.array(values, dtype=float), dims=[dim], coords={dim: np.arange(len(values))})


def _example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = xr.DataArray([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], coords=coords, dims=["time", "location"])
    obs = xr.DataArray([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]], coords=coords, dims=["time", "location"])
    return fcst, obs


# time=1: means 10.1/3 and 10.1/3; Sxy = 99.656667, Sxx = 66.006667, Syy = 157.126667
R_TIME_1 = 99.656667 / np.sqrt(66.006667 * 157.126667)  # 0.978561
# time=2: means 14/3 and 15.1/3; Sxy = 31.363333, Sxx = 27.486667, Syy = 48.446667
R_TIME_2 = 31.363333 / np.sqrt(27.486667 * 48.446667)  # 0.859467

# All six points:
# Sxy = 235.49 - 24.1*25.2/6 = 134.27
# Sxx = 192.83 - 24.1**2/6 = 96.028333
# Syy = 315.58 - 25.2**2/6 = 209.74
R_ALL = 134.27 / np.sqrt(96.028333 * 209.74)


def test_hand_computed_vector():
    fcst = _vec([1, 2, 3, 4, 5])
    obs = _vec([2, 4, 5, 4, 5])
    # means 3, 4; dx = [-2,-1,0,1,2]; dy = [-2,0,1,0,1]
    # Sxy = 4+0+0+0+2 = 6; Sxx = 10; Syy = 6
    expected = 6 / np.sqrt(10 * 6)
    np.testing.assert_allclose(pearsonr(fcst, obs).values, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "obs_values, expected",
    [
        ([3, 5, 7, 9], 1.0),  # obs = 2*fcst + 1
        ([-1, -3, -5, -7], -1.0),  # obs = -2*fcst + 1
        # dx = [-1.5,-.5,.5,1.5]; dy = [.5,-.5,-.5,.5]; Sxy = -.75+.25-.25+.75 = 0
        ([1, 0, 0, 1], 0.0),
    ],
)
def test_known_correlations(obs_values, expected):
    result = pearsonr(_vec([1, 2, 3, 4]), _vec(obs_values))
    np.testing.assert_allclose(result.values, expected, atol=1e-12)


def test_documented_example_reduce_location():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, reduce_dims="location")
    assert result.dims == ("time",)
    np.testing.assert_array_equal(result["time"].values, [1, 2])
    np.testing.assert_allclose(result.values, [R_TIME_1, R_TIME_2], rtol=1e-6)


def test_preserve_dims_matches_complementary_reduction():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, preserve_dims="time")
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [R_TIME_1, R_TIME_2], rtol=1e-6)


def test_reduce_time_preserves_location():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, reduce_dims="time")
    assert result.dims == ("location",)
    # Two points per location, and fcst and obs move in the same direction at each: r = 1
    np.testing.assert_allclose(result.values, [1.0, 1.0, 1.0], rtol=1e-12)


def test_default_reduces_all_dimensions():
    fcst, obs = _example()
    result = pearsonr(fcst, obs)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, R_ALL, rtol=1e-6)


def test_reduce_both_dimensions_as_list():
    fcst, obs = _example()
    result = pearsonr(fcst, obs, reduce_dims=["time", "location"])
    assert result.dims == ()
    np.testing.assert_allclose(result.values, R_ALL, rtol=1e-6)


def test_symmetric_in_arguments():
    fcst, obs = _example()
    np.testing.assert_allclose(pearsonr(obs, fcst).values, R_ALL, rtol=1e-6)


def test_invariant_to_positive_linear_transform():
    fcst, obs = _example()
    result = pearsonr(3.0 * fcst + 100.0, 0.5 * obs - 7.0)
    np.testing.assert_allclose(result.values, R_ALL, rtol=1e-6)


def test_negating_forecast_flips_sign():
    fcst, obs = _example()
    np.testing.assert_allclose(pearsonr(-fcst, obs).values, -R_ALL, rtol=1e-6)


def test_dimension_order_does_not_matter():
    fcst, obs = _example()
    result = pearsonr(fcst, obs.transpose("location", "time"), reduce_dims="location")
    np.testing.assert_allclose(result.sel(time=[1, 2]).values, [R_TIME_1, R_TIME_2], rtol=1e-6)


def test_dataset_inputs_computed_per_variable():
    fcst, obs = _example()
    fcst_ds = xr.Dataset({"a": fcst, "b": -fcst})
    obs_ds = xr.Dataset({"a": obs, "b": obs})
    result = pearsonr(fcst_ds, obs_ds, reduce_dims="location")
    np.testing.assert_allclose(result["a"].values, [R_TIME_1, R_TIME_2], rtol=1e-6)
    np.testing.assert_allclose(result["b"].values, [-R_TIME_1, -R_TIME_2], rtol=1e-6)


def test_mismatched_dataset_variables_raise_value_error():
    fcst, obs = _example()
    with pytest.raises(ValueError):
        pearsonr(xr.Dataset({"a": fcst}), xr.Dataset({"b": obs}))


def test_non_xarray_inputs_raise_type_error():
    with pytest.raises(TypeError):
        pearsonr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]))


# LOOKS WRONG: `preserve_dims='all'` is said to give "the absolute error at each point", but a correlation function should not return errors, and Pearson's r is undefined for a single pair (zero variance), so this text appears copied from an error metric.
# LOOKS WRONG: Raises says preserving all dimensions is a ValueError, but the `preserve_dims` description says 'all' is allowed and returns a result shaped like the forecast; I would expect only the ValueError, since r needs more than one point.
# LOOKS WRONG: the summary says the function works "between two xarray DataArrays", but the Raises section and `XarrayLike` signature indicate Datasets are accepted too, so the summary should say so.

# NOT SETTLED: missing values: when some points are NaN in `fcst` or `obs`, should those pairs be dropped (from both means and all sums) or should the result for that sample be NaN?
