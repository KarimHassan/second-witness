import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import rmse


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # errors 0.3, -0.1, -0.1; sqrt((0.09 + 0.01 + 0.01) / 3) = sqrt(0.11 / 3)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(0.11 / 3))


def test_mixed_sign_errors():
    fcst = pd.Series([1.0, 2.0, 3.0, 4.0])
    obs = pd.Series([2.0, 4.0, 3.0, 1.0])
    # errors -1, -2, 0, 3; sqrt((1 + 4 + 0 + 9) / 4) = sqrt(3.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(3.5))


def test_integer_input():
    fcst = pd.Series([1, 2])
    obs = pd.Series([2, 4])
    # errors -1, -2; sqrt((1 + 4) / 2) = sqrt(2.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(2.5))


def test_negative_values():
    fcst = pd.Series([-3.0, -4.0])
    obs = pd.Series([0.0, 0.0])
    # sqrt((9 + 16) / 2) = sqrt(12.5)
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(12.5))


def test_perfect_forecast_is_zero():
    data = pd.Series([1.5, -2.0, 300.0])
    # all errors are 0; sqrt(0 / 3) = 0
    assert rmse(data, data.copy()) == pytest.approx(0.0)


def test_single_value_is_absolute_error():
    # sqrt((2 - 7)^2 / 1) = 5
    assert rmse(pd.Series([2.0]), pd.Series([7.0])) == pytest.approx(5.0)


def test_symmetric_in_arguments():
    fcst = pd.Series([1.0, 5.0])
    obs = pd.Series([4.0, 1.0])
    # sqrt((9 + 16) / 2) = sqrt(12.5) in either order
    assert rmse(fcst, obs) == pytest.approx(np.sqrt(12.5))
    assert rmse(obs, fcst) == pytest.approx(np.sqrt(12.5))


def test_result_is_scalar():
    result = rmse(pd.Series([1.0, 2.0]), pd.Series([2.0, 4.0]))
    # one number: sqrt((1 + 4) / 2) = sqrt(2.5)
    assert np.ndim(result) == 0
    assert float(result) == pytest.approx(np.sqrt(2.5))


def test_angular_wraps_across_north():
    fcst = pd.Series([350.0, 10.0])
    obs = pd.Series([10.0, 350.0])
    # circular differences 20, 20; sqrt((400 + 400) / 2) = 20
    assert rmse(fcst, obs, is_angular=True) == pytest.approx(20.0)


def test_non_angular_default_does_not_wrap():
    fcst = pd.Series([350.0, 10.0])
    obs = pd.Series([10.0, 350.0])
    # linear differences 340, -340; sqrt(340^2) = 340
    assert rmse(fcst, obs) == pytest.approx(340.0)


def test_angular_mixed_differences():
    fcst = pd.Series([0.0, 90.0, 359.0])
    obs = pd.Series([180.0, 45.0, 1.0])
    # circular differences 180, 45, 2; sqrt((32400 + 2025 + 4) / 3) = sqrt(34429 / 3)
    assert rmse(fcst, obs, is_angular=True) == pytest.approx(np.sqrt(34429 / 3))


def test_angular_without_wrapping():
    fcst = pd.Series([30.0, 100.0])
    obs = pd.Series([60.0, 60.0])
    # differences 30, 40; sqrt((900 + 1600) / 2) = sqrt(1250)
    assert rmse(fcst, obs, is_angular=True) == pytest.approx(np.sqrt(1250))


# LOOKS WRONG: "Returns: pandas.Series" containing a single number, but the example shows np.float64; I would expect a scalar float return type, since all dimensions are reduced.
# LOOKS WRONG: the summary says "from xarray or pandas objects", but the arguments and import path are pandas-only; I would expect it to mention pandas only, with xarray users directed to scores.continuous.rmse.

# NOT SETTLED: missing values in either Series could be skipped or could make the result NaN; which is intended?
# NOT SETTLED: Series with differently ordered or partly overlapping indexes could be paired by label or by position; which is intended, and what happens to unmatched labels?
