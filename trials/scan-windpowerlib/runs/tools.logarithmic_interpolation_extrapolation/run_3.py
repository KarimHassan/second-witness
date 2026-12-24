import numpy as np
import pandas as pd  # needed only because the function's input is a DataFrame
import pytest

from windpowerlib.tools import logarithmic_interpolation_extrapolation


def _check(df, target_height, expected):
    result = logarithmic_interpolation_extrapolation(df, target_height)
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-9, atol=1e-12
    )


def test_interpolation_at_geometric_mean_height():
    df = pd.DataFrame({10: [4.0, 5.0], 1000: [8.0, 6.0]})
    # ln(100) is halfway between ln(10) and ln(1000):
    # (4 + 8) / 2 = 6.0, (5 + 6) / 2 = 5.5
    _check(df, 100, [6.0, 5.5])


def test_interpolation_general_heights():
    df = pd.DataFrame({10: [5.0, 4.0], 80: [8.0, 10.0]})
    # f(40) = f1 + (f2 - f1) * ln(40/10) / ln(80/10), with ln4 / ln8 = 2/3
    # row 0: 5 + 3 * 2/3 = 7.0
    # row 1: 4 + 6 * 2/3 = 8.0
    _check(df, 40, [7.0, 8.0])


def test_extrapolation_above_general_heights():
    df = pd.DataFrame({10: [5.0, 4.0], 80: [8.0, 10.0]})
    # f(100) = f2 + (f2 - f1) * ln(100/80) / ln(80/10), with ln8 = 3 ln2
    # row 0: 8 + 3 * ln1.25 / (3 ln2) = 8 + 0.3219280949 = 8.3219280949
    # row 1: 10 + 6 * ln1.25 / (3 ln2) = 10 + 0.6438561898 = 10.6438561898
    _check(df, 100, [8.321928094887362, 10.643856189774725])


def test_extrapolation_above_one_log_step():
    df = pd.DataFrame({10: [5.0, 6.0], 100: [7.0, 4.0]})
    # one further decade: 7 + (7 - 5) = 9.0, 4 + (4 - 6) = 2.0
    _check(df, 1000, [9.0, 2.0])


def test_extrapolation_below_one_log_step():
    df = pd.DataFrame({10: [5.0, 6.0], 100: [7.0, 4.0]})
    # one decade down: 5 - (7 - 5) = 3.0, 6 - (4 - 6) = 8.0
    _check(df, 1, [3.0, 8.0])


@pytest.mark.parametrize(
    "target_height, expected",
    [
        (10, [3.0, 9.0]),  # f(x1) = f1
        (80, [7.0, 2.0]),  # f(x2) = f2
    ],
)
def test_returns_measured_values_at_measured_heights(target_height, expected):
    df = pd.DataFrame({10: [3.0, 9.0], 80: [7.0, 2.0]})
    _check(df, target_height, expected)


def test_column_order_does_not_matter():
    df = pd.DataFrame({80: [8.0], 10: [5.0]})
    # 5 + 3 * ln(40/10) / ln(80/10) = 5 + 3 * 2/3 = 7.0
    _check(df, 40, [7.0])


def test_constant_profile_stays_constant():
    df = pd.DataFrame({10: [6.5, 0.0], 80: [6.5, 0.0]})
    # f2 - f1 = 0, so f(x) = f1
    _check(df, 135, [6.5, 0.0])


def test_non_integer_heights():
    df = pd.DataFrame({2.5: [3.0], 40.0: [7.0]})
    # ln(10/2.5) / ln(40/2.5) = ln4 / ln16 = 0.5, so 3 + 4 * 0.5 = 5.0
    _check(df, 10.0, [5.0])


def test_returns_series_with_input_index():
    index = pd.date_range("2020-01-01", periods=3, freq="h")
    df = pd.DataFrame({10: [4.0, 5.0, 6.0], 1000: [8.0, 9.0, 10.0]}, index=index)
    result = logarithmic_interpolation_extrapolation(df, 100)
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    # midpoints in ln(height): (4+8)/2 = 6, (5+9)/2 = 7, (6+10)/2 = 8
    np.testing.assert_allclose(result.to_numpy(), [6.0, 7.0, 8.0])


def test_uses_two_closest_heights_when_interpolating():
    df = pd.DataFrame({10: [1.0], 80: [7.0], 100: [8.0], 200: [20.0]})
    # closest to 90 are 80 and 100:
    # 7 + (8 - 7) * ln(90/80) / ln(100/80) = 7 + 0.117783 / 0.223144 = 7.5278
    _check(df, 90, [7.0 + np.log(90 / 80) / np.log(100 / 80)])


def test_uses_two_closest_heights_when_extrapolating_above():
    df = pd.DataFrame({10: [1.0], 80: [6.0], 120: [8.0]})
    # closest to 150 are 120 and 80:
    # 8 + (8 - 6) * ln(150/120) / ln(120/80)
    # = 8 + 2 * 0.223144 / 0.405465 = 9.10068
    _check(df, 150, [8.0 + 2.0 * np.log(150 / 120) / np.log(120 / 80)])


def test_uses_two_closest_heights_when_extrapolating_below():
    df = pd.DataFrame({160: [15.0], 40: [5.0], 80: [6.0]})
    # closest to 20 are 40 and 80:
    # 5 + (6 - 5) * ln(20/40) / ln(80/40) = 5 - 1 = 4.0
    _check(df, 20, [4.0])


# NOT SETTLED: "the two closest heights" could mean closest in height or in ln(height) (heights 10, 80, 200 with target 100 give different pairs); which distance is meant?
