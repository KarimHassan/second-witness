import numpy as np
import pytest
import xarray as xr

from xarray.computation.fit import curvefit


def linear(x, a, b):
    return a * x + b


def exponential(x, a, k):
    return a * np.exp(k * x)


def _dataset(y, x):
    return xr.Dataset({"y": ("x", np.asarray(y, dtype=float))}, coords={"x": x})


def _param_dim(coef, data_dims=()):
    extra = [d for d in coef.dims if d not in data_dims]
    assert len(extra) == 1
    return extra[0]


def _only_var(result, suffix):
    names = [n for n in result.data_vars if str(n).endswith(suffix)]
    assert len(names) == 1
    return result[names[0]]


X = np.array([0.0, 1.0, 2.0, 3.0])


def test_returns_dataset_with_named_variables():
    # y = 2x + 1 at x = 0..3 gives [1, 3, 5, 7]
    result = curvefit(_dataset([1, 3, 5, 7], X), "x", linear)
    assert isinstance(result, xr.Dataset)
    assert set(result.data_vars) == {
        "y_curvefit_coefficients",
        "y_curvefit_covariance",
    }


def test_exact_linear_coefficients_and_parameter_names():
    result = curvefit(_dataset([1, 3, 5, 7], X), "x", linear)
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef)
    assert list(coef[dim].values) == ["a", "b"]
    # data lie exactly on y = 2x + 1, so a = 2, b = 1
    np.testing.assert_allclose(coef.values, [2.0, 1.0], rtol=1e-6)


def test_noisy_linear_coefficients_and_covariance():
    result = curvefit(_dataset([1, 3, 4, 8], X), "x", linear)
    # xbar = 1.5, ybar = 16/4 = 4, Sxx = 5
    # Sxy = 4.5 + 0.5 + 0 + 6 = 11
    # a = 11/5 = 2.2, b = 4 - 2.2*1.5 = 0.7
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [2.2, 0.7], rtol=1e-6
    )
    # residuals = [0.3, 0.1, -1.1, 0.7], SSR = 1.8, s2 = 1.8/(4-2) = 0.9
    # var(a) = 0.9/5 = 0.18
    # var(b) = 0.9*(1/4 + 1.5**2/5) = 0.63
    # cov(a,b) = -0.9*1.5/5 = -0.27
    np.testing.assert_allclose(
        result["y_curvefit_covariance"].values,
        [[0.18, -0.27], [-0.27, 0.63]],
        rtol=1e-5,
    )


def test_kwargs_are_passed_to_scipy():
    result = curvefit(
        _dataset([1, 3, 4, 8], X),
        "x",
        linear,
        kwargs={"sigma": np.ones(4), "absolute_sigma": True},
    )
    # covariance is (J^T J)^-1 with no residual scaling:
    # var(a) = 1/5 = 0.2, var(b) = 1/4 + 2.25/5 = 0.7, cov = -1.5/5 = -0.3
    np.testing.assert_allclose(
        result["y_curvefit_covariance"].values,
        [[0.2, -0.3], [-0.3, 0.7]],
        rtol=1e-5,
    )


def test_nonlinear_exponential_fit():
    t = np.linspace(0.0, 4.0, 20)
    obj = _dataset(3.0 * np.exp(-0.5 * t), t)
    result = curvefit(obj, "x", exponential, p0={"a": 2.0, "k": -1.0})
    # data generated with a = 3, k = -0.5
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [3.0, -0.5], rtol=1e-5
    )


def test_dataarray_input():
    obj = xr.DataArray([1.0, 3.0, 5.0, 7.0], dims="x", coords={"x": X})
    result = curvefit(obj, "x", linear)
    assert isinstance(result, xr.Dataset)
    # y = 2x + 1
    np.testing.assert_allclose(
        _only_var(result, "curvefit_coefficients").values, [2.0, 1.0], rtol=1e-6
    )
    assert _only_var(result, "curvefit_covariance").shape == (2, 2)


def test_each_dataset_variable_is_fitted():
    obj = xr.Dataset(
        # u = 2x + 1, v = -x + 4
        {"u": ("x", [1.0, 3.0, 5.0, 7.0]), "v": ("x", [4.0, 3.0, 2.0, 1.0])},
        coords={"x": X},
    )
    result = curvefit(obj, "x", linear)
    np.testing.assert_allclose(
        result["u_curvefit_coefficients"].values, [2.0, 1.0], rtol=1e-6
    )
    np.testing.assert_allclose(
        result["v_curvefit_coefficients"].values, [-1.0, 4.0], rtol=1e-6
    )
    assert "u_curvefit_covariance" in result
    assert "v_curvefit_covariance" in result


def test_unreduced_dimension_is_fitted_independently():
    obj = xr.Dataset(
        # s=10: 2x + 1; s=20: -3x + 5
        {"y": (("s", "x"), [[1.0, 3.0, 5.0, 7.0], [5.0, 2.0, -1.0, -4.0]])},
        coords={"s": [10, 20], "x": X},
    )
    result = curvefit(obj, "x", linear)
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef, ("s",))
    np.testing.assert_array_equal(coef["s"].values, [10, 20])
    np.testing.assert_allclose(
        coef.transpose("s", dim).values, [[2.0, 1.0], [-3.0, 5.0]], rtol=1e-6
    )
    assert result["y_curvefit_covariance"].sizes["s"] == 2


@pytest.mark.parametrize("reduce_dims", ["lat", ["lat"]])
def test_reduce_dims_pools_points(reduce_dims):
    obj = xr.Dataset(
        # lat 0: 2t + 1; lat 1: 2t + 3
        {"y": (("lat", "t"), [[1.0, 3.0, 5.0, 7.0], [3.0, 5.0, 7.0, 9.0]])},
        coords={"lat": [0, 1], "t": X},
    )
    result = curvefit(obj, "t", linear, reduce_dims=reduce_dims)
    coef = result["y_curvefit_coefficients"]
    assert "lat" not in coef.dims
    # same slope 2; pooled intercept = (1 + 3)/2 = 2
    np.testing.assert_allclose(coef.values, [2.0, 2.0], rtol=1e-6)


def test_non_dimension_coordinate_by_name():
    obj = xr.Dataset(
        # y = 0.5*s + 4 at s = [0, 10, 20, 30]
        {"y": ("t", [4.0, 9.0, 14.0, 19.0])},
        coords={"t": X, "s": ("t", [0.0, 10.0, 20.0, 30.0])},
    )
    result = curvefit(obj, "s", linear)
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [0.5, 4.0], rtol=1e-6
    )


def test_dataarray_as_coordinate():
    obj = xr.Dataset({"y": ("t", [4.0, 9.0, 14.0, 19.0])}, coords={"t": X})
    s = xr.DataArray([0.0, 10.0, 20.0, 30.0], dims="t", coords={"t": X})
    result = curvefit(obj, s, linear)
    # y = 0.5*s + 4
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [0.5, 4.0], rtol=1e-6
    )


@pytest.mark.parametrize(
    "coords, expected",
    [
        # y = 2x + 3z + 1
        (["x", "z"], [2.0, 3.0, 1.0]),
        # arguments swapped: first coefficient now multiplies z
        (["z", "x"], [3.0, 2.0, 1.0]),
    ],
)
def test_multiple_coordinates_follow_argument_order(coords, expected):
    def plane(v, a, b, c):
        return a * v[0] + b * v[1] + c

    x = np.array([0.0, 1.0, 2.0])
    z = np.array([0.0, 1.0, 3.0, 4.0])
    y = 2.0 * x[:, None] + 3.0 * z[None, :] + 1.0
    obj = xr.Dataset({"y": (("x", "z"), y)}, coords={"x": x, "z": z})
    result = curvefit(obj, coords, plane)
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, expected, rtol=1e-6
    )


def test_skipna_ignores_missing_values():
    x = np.arange(6.0)
    # 2x + 1 with two points missing
    y = [1.0, np.nan, 5.0, 7.0, np.nan, 11.0]
    result = curvefit(_dataset(y, x), "x", linear)
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [2.0, 1.0], rtol=1e-6
    )


def test_skipna_is_applied_per_fit():
    obj = xr.Dataset(
        # s=0: 2x + 1; s=1: x + 2; missing in different places
        {"y": (("s", "x"), [[1.0, np.nan, 5.0, 7.0], [2.0, 3.0, 4.0, np.nan]])},
        coords={"s": [0, 1], "x": X},
    )
    result = curvefit(obj, "x", linear)
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef, ("s",))
    np.testing.assert_allclose(
        coef.transpose("s", dim).values, [[2.0, 1.0], [1.0, 2.0]], rtol=1e-6
    )


@pytest.mark.parametrize("guess, expected", [(1.0, 2.0), (-1.0, -2.0)])
def test_p0_selects_the_solution(guess, expected):
    def squared(x, a):
        return a**2 * x

    # y = 4x, so a = +2 or -2; the starting sign picks the branch
    result = curvefit(_dataset(4.0 * X, X), "x", squared, p0={"a": guess})
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [expected], rtol=1e-5
    )


def test_partial_p0_leaves_others_at_scipy_default():
    def squares(x, a, b):
        return a**2 * x + b**2

    # y = 4x + 9; a starts at -1 so a = -2; b starts at default 1 so b = +3
    result = curvefit(_dataset(4.0 * X + 9.0, X), "x", squares, p0={"a": -1.0})
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [-2.0, 3.0], rtol=1e-5
    )


def test_dataarray_p0_is_broadcast_over_fits():
    def squared(x, a):
        return a**2 * x

    obj = xr.Dataset(
        {"y": (("s", "x"), np.tile(4.0 * X, (2, 1)))},
        coords={"s": [0, 1], "x": X},
    )
    guess = xr.DataArray([1.0, -1.0], dims="s", coords={"s": [0, 1]})
    result = curvefit(obj, "x", squared, p0={"a": guess})
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef, ("s",))
    # a**2 = 4; sign follows each starting guess
    np.testing.assert_allclose(
        coef.transpose("s", dim).values, [[2.0], [-2.0]], rtol=1e-5
    )


def test_bounds_on_one_parameter():
    result = curvefit(
        _dataset([1, 3, 5, 7], X), "x", linear, bounds={"a": (0.0, 1.0)}
    )
    # unconstrained a = 2 exceeds the bound, so a = 1
    # b = mean(y - 1*x) = mean([1, 2, 3, 4]) = 2.5
    np.testing.assert_allclose(
        result["y_curvefit_coefficients"].values, [1.0, 2.5], atol=1e-4
    )


def test_dataarray_bounds_are_broadcast_over_fits():
    obj = xr.Dataset(
        {"y": (("s", "x"), np.tile(2.0 * X + 1.0, (2, 1)))},
        coords={"s": [0, 1], "x": X},
    )
    upper = xr.DataArray([1.0, 5.0], dims="s", coords={"s": [0, 1]})
    result = curvefit(obj, "x", linear, bounds={"a": (-10.0, upper)})
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef, ("s",))
    # s=0: a capped at 1, b = mean([1, 2, 3, 4]) = 2.5
    # s=1: cap 5 is inactive, a = 2, b = 1
    np.testing.assert_allclose(
        coef.transpose("s", dim).values, [[1.0, 2.5], [2.0, 1.0]], atol=1e-4
    )


def test_param_names_for_variadic_function():
    def poly(x, *params):
        return params[0] * x + params[1]

    result = curvefit(
        _dataset([1, 3, 5, 7], X), "x", poly, param_names=["slope", "icpt"]
    )
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef)
    assert list(coef[dim].values) == ["slope", "icpt"]
    # y = 2x + 1
    np.testing.assert_allclose(coef.values, [2.0, 1.0], rtol=1e-6)


def test_errors_raise_propagates_optimizer_failure():
    t = np.linspace(0.0, 4.0, 20)
    obj = _dataset(2.0 * np.exp(0.5 * t), t)
    with pytest.raises(RuntimeError):
        curvefit(
            obj,
            "x",
            exponential,
            p0={"a": 100.0, "k": -3.0},
            kwargs={"maxfev": 3},
        )


def test_errors_ignore_gives_nan_only_where_fit_failed():
    t = np.linspace(0.0, 4.0, 20)
    y = 2.0 * np.exp(0.5 * t)
    obj = xr.Dataset(
        {"y": (("s", "x"), np.stack([y, y]))}, coords={"s": [0, 1], "x": t}
    )
    # s=0 starts at the exact solution; s=1 starts far away and
    # cannot converge within 10 function evaluations
    a0 = xr.DataArray([2.0, 100.0], dims="s", coords={"s": [0, 1]})
    k0 = xr.DataArray([0.5, -3.0], dims="s", coords={"s": [0, 1]})
    result = curvefit(
        obj,
        "x",
        exponential,
        p0={"a": a0, "k": k0},
        errors="ignore",
        kwargs={"maxfev": 10},
    )
    coef = result["y_curvefit_coefficients"]
    dim = _param_dim(coef, ("s",))
    values = coef.transpose("s", dim).values
    np.testing.assert_allclose(values[0], [2.0, 0.5], rtol=1e-6)
    assert np.all(np.isnan(values[1]))
    cov = result["y_curvefit_covariance"].transpose("s", ...).values
    assert np.all(np.isnan(cov[1]))


# LOOKS WRONG: `func` must return an array of length `len(x)`, expected the number of data points, because when `x` is a sequence such as (x0, x1), `len(x)` is the number of coordinates.
# LOOKS WRONG: errors are said to come from `scipy.optimize_curve_fit`, expected `scipy.optimize.curve_fit`, because the former is not the name of the wrapped function.
# NOT SETTLED: outputs are named `[var]_curvefit_...`, so what are they called for a DataArray input, and does the DataArray's own name become the prefix?
# NOT SETTLED: when one slice has fewer non-missing points than parameters, should `errors="ignore"` give NaN for it, or does it cover only optimizer convergence failures?
