import numpy as np
import pandas as pd
import pytest

from pyet.radiation import jensen_haise


def series(values, start="2021-06-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def assert_matches(result, numerator, tmean, rtol=1e-3):
    """Check result == numerator / lambda.

    The documentation does not define lambda, so either standard FAO-56 value
    is accepted: the constant 2.45, or 2.501 - 0.002361 * T (MJ kg-1).
    One convention must hold for the whole series.
    """
    values = np.asarray(result, dtype=float)
    numerator = np.asarray(numerator, dtype=float)
    tmean = np.asarray(tmean, dtype=float)
    constant = numerator / 2.45
    variable = numerator / (2.501 - 0.002361 * tmean)
    assert values.shape == numerator.shape
    assert np.allclose(values, constant, rtol=rtol, atol=1e-9) or np.allclose(
        values, variable, rtol=rtol, atol=1e-9
    ), f"got {values}, expected {constant} or {variable}"


def fao56_ra(index, lat):
    """Extraterrestrial radiation, FAO-56 equations 21 and 23-25."""
    j = index.dayofyear.to_numpy()
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    ws = np.arccos(-np.tan(lat) * np.tan(delta))
    return (
        24 * 60 / np.pi * 0.0820 * dr
        * (
            ws * np.sin(lat) * np.sin(delta)
            + np.cos(lat) * np.cos(delta) * np.sin(ws)
        )
    )


def test_method0_single_value_where_both_lambdas_agree():
    # lambda(21.6) = 2.501 - 0.002361 * 21.6 = 2.4500
    # 0.025 * (21.6 + 3) * 20 = 12.3; 12.3 / 2.45 = 5.020408
    result = jensen_haise(series([21.6]), rs=series([20.0]))
    assert result.iloc[0] == pytest.approx(5.020408, rel=1e-4)


def test_method0_series_with_defaults():
    tmean = series([0.0, 10.0, 30.0])
    rs = series([10.0, 15.0, 25.0])
    # 0.025 * (0 + 3) * 10  = 0.75
    # 0.025 * (10 + 3) * 15 = 4.875
    # 0.025 * (30 + 3) * 25 = 20.625
    result = jensen_haise(tmean, rs=rs)
    assert_matches(result, [0.75, 4.875, 20.625], tmean)


def test_method0_returns_series_with_input_index():
    tmean = series([12.0, 18.0, 24.0])
    result = jensen_haise(tmean, rs=series([11.0, 16.0, 21.0]))
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


def test_method0_custom_cr_and_tx():
    tmean = series([20.0])
    # 0.03 * (20 - (-5)) * 18 = 13.5
    result = jensen_haise(tmean, rs=series([18.0]), cr=0.03, tx=-5)
    assert_matches(result, [13.5], tmean)


def test_method0_explicit_equals_default():
    tmean = series([5.0, 25.0])
    rs = series([8.0, 22.0])
    # 0.025 * 8 * 8 = 1.6; 0.025 * 28 * 22 = 15.4
    result = jensen_haise(tmean, rs=rs, method=0)
    assert_matches(result, [1.6, 15.4], tmean)


def test_method0_negative_values_clipped_by_default():
    tmean = series([-10.0, 10.0])
    # 0.025 * (-10 + 3) * 10 = -1.75 -> clipped to 0
    # 0.025 * (10 + 3) * 10 = 3.25
    result = jensen_haise(tmean, rs=series([10.0, 10.0]))
    assert_matches(result, [0.0, 3.25], tmean)


def test_method0_negative_values_kept_without_clipping():
    tmean = series([-10.0])
    # 0.025 * (-10 + 3) * 10 = -1.75
    result = jensen_haise(tmean, rs=series([10.0]), clip_zero=False)
    assert_matches(result, [-1.75], tmean)


def test_method1_fao56_example_8():
    # FAO-56 example 8: 3 September, 20 degrees S, Ra = 32.2 MJ m-2 d-1
    # 32.2 * (20 + 5) / 68 = 11.838235
    tmean = series([20.0], start="2021-09-03")
    result = jensen_haise(tmean, lat=np.deg2rad(-20), method=1)
    assert_matches(result, [11.838235], tmean, rtol=3e-3)


def test_method1_across_seasons():
    index = pd.DatetimeIndex(pd.date_range("2021-01-01", "2021-12-31", freq="D"))
    tmean = pd.Series(np.linspace(0.0, 25.0, len(index)), index=index)
    lat = 0.9
    # documented equation: Ra * (T + 5) / (68 * lambda), Ra from FAO-56 eq. 21
    numerator = fao56_ra(index, lat) * (tmean.to_numpy() + 5) / 68
    result = jensen_haise(tmean, lat=lat, method=1)
    assert_matches(result, numerator, tmean, rtol=3e-3)
    assert result.index.equals(index)


def test_method1_negative_values_clipped_by_default():
    # T + 5 = -5, so the equation is negative and is replaced by 0
    tmean = series([-10.0])
    result = jensen_haise(tmean, lat=0.9, method=1)
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_method1_negative_values_kept_without_clipping():
    tmean = series([-10.0])
    lat = 0.9
    # Ra * (-10 + 5) / 68
    numerator = fao56_ra(tmean.index, lat) * -5 / 68
    result = jensen_haise(tmean, lat=lat, method=1, clip_zero=False)
    assert_matches(result, numerator, tmean, rtol=3e-3)


# LOOKS WRONG: method 1 is stated as Ra(T+5)/(68 lambda) "after Oudin 2005", I would expect a divisor of 100 for Oudin's formula, because 68 belongs to the McGuinness-Bordne formula that Oudin compared and modified.
# LOOKS WRONG: the example is `jensen_haise(tmean, lat)`, I would expect `jensen_haise(tmean, rs)` or `jensen_haise(tmean, lat=lat, method=1)`, because the second positional argument is rs, so lat would be read as radiation.
# LOOKS WRONG: cr is given as dimensionless [-], I would expect [°C-1], because cr * (tmean - tx) must be dimensionless.

# NOT SETTLED: lambda is not defined, so should it be the constant 2.45 MJ kg-1 or the temperature-dependent 2.501 - 0.002361 * tmean?
