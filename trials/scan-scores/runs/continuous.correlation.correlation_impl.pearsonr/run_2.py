import numpy as np
import pytest
import xarray as xr

from scores.continuous.correlation.correlation_impl import pearsonr


def _da(values, dims=("x",), coords=None):
    return xr.DataArray(np.array(values, dtype=float), dims=list(dims), coords=coords)


# x = [1,2,3,4,5], mean 3, deviations [-2,-1,0,1,2]
# y = [2,4,5,4,5], mean 4, deviations [-2,0,1,0,1]
# sum(dx*dy) = 4+0+0+0+2 = 6; sum(dx^2) = 10; sum(dy^2) = 4+0+1+0+1 = 6
X = [1, 2, 3, 4, 5]
Y = [2, 4, 5, 4, 5]
R_XY = 6 / np.sqrt(10 * 6)  # 0.7745966692


def _grid():
    # time=1: X against Y, r = 6/sqrt(60)
    # time=2: X against [5,4,3,2,1]: sum(dx*dy) = -10, sum(dy^2) = 10, r = -10/sqrt(10*10) = -1
    coords = {"time": [1, 2], "x": [0, 1, 2, 3, 4]}
    fcst = _da([X, X], ("time", "x"), coords)
    obs = _da([Y, [5, 4, 3, 2, 1]], ("time", "x"), coords)
    return fcst, obs


def test_hand_computed_value():
    result = pearsonr(_da(X), _da(Y))
    assert result.dims == ()
    np.testing.assert_allclose(result.values, R_XY)


def test_symmetric_in_arguments():
    # The equation is unchanged when x and y are swapped: 6/sqrt(60)
    np.testing.assert_allclose(pearsonr(_da(Y), _da(X)).values, R_XY)


@pytest.mark.parametrize(
    "slope, intercept, expected",
    [
        (3.0, 2.0, 1.0),  # dy = 3*dx, r = 3*10/sqrt(10*90) = 1
        (-2.0, 7.0, -1.0),  # dy = -2*dx, r = -2*10/sqrt(10*40) = -1
    ],
)
def test_exact_linear_relationship(slope, intercept, expected):
    obs = _da([slope * v + intercept for v in X])
    np.testing.assert_allclose(pearsonr(_da(X), obs).values, expected)


def test_zero_correlation():
    # x = [-1,0,1], y = [1,-2,1], both mean 0: sum(dx*dy) = -1+0+1 = 0, r = 0
    result = pearsonr(_da([-1, 0, 1]), _da([1, -2, 1]))
    np.testing.assert_allclose(result.values, 0.0, atol=1e-12)


def test_invariant_to_positive_linear_transform():
    # Scaling and shifting cancel between numerator and denominator: 6/sqrt(60)
    fcst = _da([10 * v + 100 for v in X])
    obs = _da([0.5 * v - 30 for v in Y])
    np.testing.assert_allclose(pearsonr(fcst, obs).values, R_XY)


def test_reduce_dims():
    fcst, obs = _grid()
    result = pearsonr(fcst, obs, reduce_dims="x")
    assert result.dims == ("time",)
    np.testing.assert_array_equal(result["time"].values, [1, 2])
    np.testing.assert_allclose(result.values, [R_XY, -1.0])  # see _grid


def test_preserve_dims():
    fcst, obs = _grid()
    result = pearsonr(fcst, obs, preserve_dims="time")
    assert result.dims == ("time",)
    np.testing.assert_allclose(result.values, [R_XY, -1.0])  # see _grid


def test_default_reduces_all_dimensions():
    fcst, obs = _grid()
    # pooled x: two copies of X, mean 3, sum(dx^2) = 10+10 = 20
    # pooled y: Y then [5,4,3,2,1], sum = 20+15 = 35, mean 3.5
    # sum(y^2) = 86+55 = 141; sum(dy^2) = 141 - 10*3.5^2 = 18.5
    # sum(dx*dy) = sum(dx*y): first row 6, second row -10, total -4
    expected = -4 / np.sqrt(20 * 18.5)  # -0.2079725828
    result = pearsonr(fcst, obs)
    assert result.dims == ()
    np.testing.assert_allclose(result.values, expected)


def test_documented_example():
    coords = {"time": [1, 2], "location": ["A", "B", "C"]}
    fcst = _da([[0.1, 10.0, 0.0], [0.4, 7.1, 6.5]], ("time", "location"), coords)
    obs = _da([[-3.4, 13.4, 0.1], [0.4, 10.2, 4.5]], ("time", "location"), coords)
    # time=1: means 10.1/3 and 10.1/3; sum(dx*dy) = 298.97/3,
    #         sum(dx^2) = 198.02/3, sum(dy^2) = 471.38/3
    # time=2: means 14/3 and 15.1/3; sum(dx*dy) = 94.09/3,
    #         sum(dx^2) = 82.46/3, sum(dy^2) = 145.34/3
    expected = [
        298.97 / np.sqrt(198.02 * 471.38),  # 0.97856
        94.09 / np.sqrt(82.46 * 145.34),  # 0.85947
    ]
    result = pearsonr(fcst, obs, reduce_dims="location")
    np.testing.assert_allclose(result.values, expected)


def test_dataset_inputs():
    fcst = xr.Dataset({"a": _da(X), "b": _da(X)})
    obs = xr.Dataset({"a": _da(Y), "b": _da([5, 4, 3, 2, 1])})
    result = pearsonr(fcst, obs)
    assert isinstance(result, xr.Dataset)
    np.testing.assert_allclose(result["a"].values, R_XY)  # 6/sqrt(60)
    np.testing.assert_allclose(result["b"].values, -1.0)  # -10/sqrt(10*10)


def test_mismatched_dataset_variables_raise():
    with pytest.raises(ValueError):
        pearsonr(xr.Dataset({"a": _da(X)}), xr.Dataset({"b": _da(Y)}))


def test_non_xarray_input_raises():
    with pytest.raises(TypeError):
        pearsonr(np.array(X), np.array(Y))


# LOOKS WRONG: preserve_dims="all" is said to give "the absolute error at each point", I would expect no such statement, since Pearson's r is not an absolute error and is undefined for a single pair.
# LOOKS WRONG: "Raises" says preserving all dimensions raises ValueError, but the preserve_dims text says 'all' is allowed and returns a result shaped like the forecast; these contradict, and raising is what I would expect for a correlation.
# NOT SETTLED: missing values; should a NaN in fcst or obs drop that pair (with means and sums over the remaining pairs) or make the result NaN?
