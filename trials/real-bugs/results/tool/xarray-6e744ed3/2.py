import numpy as np
import pytest

from xarray.computation.fit import curvefit
from xarray.core.dataarray import DataArray
from xarray.core.variable import Variable


def line(x, a, b):
    return a * x + b


def slope(x, a):
    return a * x


def squared_slope(x, a):
    return a**2 * x


def pick(result, suffix):
    names = [n for n in result.data_vars if str(n).endswith(suffix)]
    assert len(names) == 1
    return result[names[0]]


def coef(result):
    return pick(result, "curvefit_coefficients")


def cov(result):
    return pick(result, "curvefit_covariance")


def param(array, name):
    # Find the parameter dimension by its labels, not by an assumed name.
    dims = [d for d in array.dims if d in array.coords and name in array[d].values]
    assert len(dims) == 1
    return array.sel({dims[0]: name})


def make_1d(y, x=None):
    y = np.asarray(y, dtype=float)
    x = np.arange(y.size, dtype=float) if x is None else np.asarray(x, dtype=float)
    return DataArray(y, coords={"x": x}, dims="x")


def make_lat(rows):
    rows = np.asarray(rows, dtype=float)
    return DataArray(
        rows,
        coords={"lat": [10, 20], "x": np.arange(rows.shape[1], dtype=float)},
        dims=("lat", "x"),
    )


def test_exact_line_is_recovered():
    # y = 2x + 1 at x = 0..4
    result = curvefit(make_1d([1, 3, 5, 7, 9]), "x", line)
    assert param(coef(result), "a").item() == pytest.approx(2.0)
    assert param(coef(result), "b").item() == pytest.approx(1.0)


def test_noisy_line_coefficients_and_covariance():
    # x = 0..3, y = [1, 3, 4, 8]: xbar = 1.5, ybar = 4, Sxx = 5, Sxy = 11
    result = curvefit(make_1d([1, 3, 4, 8]), "x", line)
    # a = 11 / 5 = 2.2; b = 4 - 2.2 * 1.5 = 0.7
    assert param(coef(result), "a").item() == pytest.approx(2.2)
    assert param(coef(result), "b").item() == pytest.approx(0.7)
    # residuals [0.3, 0.1, -1.1, 0.7]: SSR = 1.8; s2 = 1.8 / (4 - 2) = 0.9
    # var(a) = 0.9 / 5 = 0.18; var(b) = 0.9 * (1/4 + 1.5**2 / 5) = 0.63
    # cov(a, b) = -1.5 * 0.18 = -0.27
    expected = np.array([[0.18, -0.27], [-0.27, 0.63]])
    np.testing.assert_allclose(cov(result).values, expected, rtol=1e-5)


def test_dataset_output_names_and_values():
    x = np.arange(5.0)
    ds = make_1d(2 * x + 1).to_dataset(name="first")
    ds["second"] = make_1d(-3 * x + 4)
    result = curvefit(ds, "x", line)
    assert set(result.data_vars) == {
        "first_curvefit_coefficients",
        "first_curvefit_covariance",
        "second_curvefit_coefficients",
        "second_curvefit_covariance",
    }
    # first: a = 2, b = 1; second: a = -3, b = 4
    first = result["first_curvefit_coefficients"]
    second = result["second_curvefit_coefficients"]
    assert param(first, "a").item() == pytest.approx(2.0)
    assert param(first, "b").item() == pytest.approx(1.0)
    assert param(second, "a").item() == pytest.approx(-3.0)
    assert param(second, "b").item() == pytest.approx(4.0)


def test_other_dimensions_are_fitted_independently():
    x = np.arange(5.0)
    data = make_lat([2 * x + 1, -x + 3])
    result = curvefit(data, "x", line)
    # lat 10: a = 2, b = 1; lat 20: a = -1, b = 3
    np.testing.assert_array_equal(coef(result)["lat"].values, [10, 20])
    np.testing.assert_allclose(param(coef(result), "a").values, [2, -1], atol=1e-7)
    np.testing.assert_allclose(param(coef(result), "b").values, [1, 3], atol=1e-7)


def test_reduce_dims_pools_all_points():
    x = np.arange(4.0)
    data = make_lat([2 * x, 2 * x + 2])
    result = curvefit(data, "x", line, reduce_dims="lat")
    # same x for both rows, so pooled a = 2 and b = (0 + 2) / 2 = 1
    assert "lat" not in coef(result).dims
    assert param(coef(result), "a").item() == pytest.approx(2.0)
    assert param(coef(result), "b").item() == pytest.approx(1.0)


def test_two_coordinates_follow_function_argument_order():
    def plane(xy, a, b):
        u, v = xy
        return a * u + b * v

    u = np.array([0.0, 1.0, 2.0])
    v = np.array([0.0, 1.0, 3.0, 4.0])
    values = 2 * u[:, None] + 5 * v[None, :]
    data = DataArray(values, coords={"u": u, "v": v}, dims=("u", "v"))
    result = curvefit(data, ["u", "v"], plane)
    # values = 2u + 5v, so a = 2, b = 5
    assert param(coef(result), "a").item() == pytest.approx(2.0)
    assert param(coef(result), "b").item() == pytest.approx(5.0)


def test_coordinate_supplied_as_dataarray():
    data = DataArray([0.0, 3.0, 12.0, 27.0], dims="t")
    squared = DataArray([0.0, 1.0, 4.0, 9.0], dims="t")
    result = curvefit(data, squared, slope)
    # data = 3 * squared, so a = 3
    assert param(coef(result), "a").item() == pytest.approx(3.0)


def test_non_dimension_coordinate_by_name():
    data = DataArray(
        [1.0, 5.0, 9.0],
        coords={"elapsed": Variable("t", [0.0, 2.0, 4.0])},
        dims="t",
    )
    result = curvefit(data, "elapsed", line)
    # slope = (9 - 1) / (4 - 0) = 2; intercept = 1
    assert param(coef(result), "a").item() == pytest.approx(2.0)
    assert param(coef(result), "b").item() == pytest.approx(1.0)


def test_skipna_drops_missing_values():
    result = curvefit(make_1d([1, 3, np.nan, 7, 9]), "x", line)
    # remaining points all lie on y = 2x + 1
    assert param(coef(result), "a").item() == pytest.approx(2.0)
    assert param(coef(result), "b").item() == pytest.approx(1.0)


def test_skipna_with_reduce_dims():
    data = make_lat([[0, np.nan, 4, 6], [2, 4, 6, np.nan]])
    result = curvefit(data, "x", line, reduce_dims=["lat"])
    # points (0,0), (2,4), (3,6), (0,2), (1,4), (2,6):
    # xbar = 8/6 = 4/3; ybar = 22/6 = 11/3
    # Sxy = sum(xy) - 6*xbar*ybar = (0+8+18+0+4+12) - 88/3 = 38/3
    # Sxx = (0+4+9+0+1+4) - 6*16/9 = 22/3
    # a = 38/22 = 19/11; b = 11/3 - (19/11)*(4/3) = 15/11
    assert param(coef(result), "a").item() == pytest.approx(19 / 11)
    assert param(coef(result), "b").item() == pytest.approx(15 / 11)


def test_param_names_for_variadic_function():
    def poly(x, *c):
        return c[0] + c[1] * x

    result = curvefit(
        make_1d([4, 7, 10, 13]), "x", poly, param_names=["offset", "rate"]
    )
    # y = 4 + 3x
    assert param(coef(result), "offset").item() == pytest.approx(4.0)
    assert param(coef(result), "rate").item() == pytest.approx(3.0)


@pytest.mark.parametrize("guess, expected", [(1.5, 2.0), (-1.5, -2.0)])
def test_p0_selects_the_solution(guess, expected):
    # y = 4x = a**2 * x, so a = +2 or -2, on the side of the initial guess
    result = curvefit(
        make_1d([0, 4, 8, 12]), "x", squared_slope, p0={"a": guess}
    )
    assert param(coef(result), "a").item() == pytest.approx(expected)


def test_p0_as_dataarray_is_broadcast():
    x = np.arange(4.0)
    data = make_lat([4 * x, 4 * x])
    guess = DataArray([1.5, -1.5], coords={"lat": [10, 20]}, dims="lat")
    result = curvefit(data, "x", squared_slope, p0={"a": guess})
    # a**2 = 4; sign follows each guess
    np.testing.assert_allclose(param(coef(result), "a").values, [2, -2])


def test_partial_p0():
    def model(x, a, b):
        return a**2 * x + b

    result = curvefit(make_1d([1, 5, 9, 13]), "x", model, p0={"a": -1.5})
    # y = 4x + 1: a = -sqrt(4) = -2, b = 1
    assert param(coef(result), "a").item() == pytest.approx(-2.0)
    assert param(coef(result), "b").item() == pytest.approx(1.0)


def test_partial_bounds_constrain_only_named_parameter():
    # y = 3x + 2 with a restricted to [0, 1]
    result = curvefit(
        make_1d([2, 5, 8, 11, 14]), "x", line, bounds={"a": (0.0, 1.0)}
    )
    # a sits at 1; b = mean(y - x) = mean([2, 4, 6, 8, 10]) = 6
    assert param(coef(result), "a").item() == pytest.approx(1.0, abs=1e-4)
    assert param(coef(result), "b").item() == pytest.approx(6.0, abs=1e-3)


def test_bounds_as_dataarray_are_broadcast():
    x = np.arange(4.0)
    data = make_lat([2 * x, 2 * x])
    upper = DataArray([1.0, 10.0], coords={"lat": [10, 20]}, dims="lat")
    result = curvefit(data, "x", slope, bounds={"a": (0.0, upper)})
    # true slope 2: clipped to 1 at lat 10, free at lat 20
    np.testing.assert_allclose(
        param(coef(result), "a").values, [1.0, 2.0], rtol=1e-4
    )


def test_kwargs_are_passed_to_curve_fit():
    def constant(x, c):
        return c * np.ones_like(x)

    result = curvefit(
        make_1d([1, 3]), "x", constant, kwargs={"sigma": np.array([1.0, 2.0])}
    )
    # weights 1/sigma**2 = [1, 0.25]: c = (1 + 0.75) / 1.25 = 1.4
    assert param(coef(result), "c").item() == pytest.approx(1.4)


def exponential(x, k):
    return np.exp(k * x)


def test_errors_raise_by_default():
    data = make_1d(np.exp(2 * np.arange(4.0)))
    with pytest.raises(RuntimeError):
        curvefit(data, "x", exponential, p0={"k": 0.0}, kwargs={"maxfev": 1})


def test_errors_ignore_gives_nan():
    data = make_1d(np.exp(2 * np.arange(4.0)))
    result = curvefit(
        data,
        "x",
        exponential,
        p0={"k": 0.0},
        errors="ignore",
        kwargs={"maxfev": 1},
    )
    assert np.isnan(coef(result).values).all()
    assert np.isnan(cov(result).values).all()


def test_errors_ignore_keeps_successful_fits():
    x = np.arange(4.0)
    data = make_lat([np.exp(0.5 * x), np.exp(3 * x)])
    guess = DataArray([0.5, 0.0], coords={"lat": [10, 20]}, dims="lat")
    result = curvefit(
        data,
        "x",
        exponential,
        p0={"k": guess},
        errors="ignore",
        kwargs={"maxfev": 6},
    )
    # lat 10 starts at its solution k = 0.5; lat 20 cannot reach k = 3 in time
    k = param(coef(result), "k")
    assert k.sel(lat=10).item() == pytest.approx(0.5)
    assert np.isnan(k.sel(lat=20).item())
    assert np.isnan(cov(result).sel(lat=20).values).all()


# LOOKS WRONG: `func` returns an array "of length `len(x)`", I would expect one value per data point, because when `x` is a sequence of coordinates `len(x)` is the number of coordinates.
# LOOKS WRONG: errors come from `scipy.optimize_curve_fit`, I would expect `scipy.optimize.curve_fit`, because that is the function named elsewhere in the documentation.

# NOT SETTLED: the outputs are named "[var]_curvefit_coefficients", but a DataArray may be unnamed. What are the output variables called for named and unnamed DataArray input?
# NOT SETTLED: the parameter dimension of the coefficients and the two covariance dimensions are not named. What are these dimensions called?
