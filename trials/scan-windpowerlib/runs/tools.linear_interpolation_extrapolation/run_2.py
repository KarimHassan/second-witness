import numpy as np
import pandas as pd  # needed only because the function's input is a DataFrame
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(heights, rows):
    index = pd.date_range("2012-01-01", periods=len(rows), freq="h")
    return pd.DataFrame(
        np.array(rows, dtype=float), index=index, columns=np.array(heights)
    )


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "target, expected",
    [
        # (6-3)/(80-10)*(45-10)+3 = 4.5; (6-4)/70*35+4 = 5.0
        (45, [4.5, 5.0]),
        # 3/70*90+3 = 48/7; 2/70*90+4 = 46/7
        (100, [48 / 7, 46 / 7]),
        # 3/70*(-5)+3 = 39/14; 2/70*(-5)+4 = 27/7
        (5, [39 / 14, 27 / 7]),
    ],
)
def test_two_heights(target, expected):
    df = make_df([10, 80], [[3, 6], [4, 6]])
    check(linear_interpolation_extrapolation(df, target), expected)


def test_returns_series_with_input_index():
    df = make_df([10, 80], [[3, 6], [4, 6]])
    result = linear_interpolation_extrapolation(df, 45)
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)


@pytest.mark.parametrize(
    "target, expected",
    [
        # at x1 = 10: f(x1) = 3, 4
        (10, [3.0, 4.0]),
        # at x2 = 80: f(x2) = 6, 9
        (80, [6.0, 9.0]),
    ],
)
def test_target_at_given_height(target, expected):
    df = make_df([10, 80], [[3, 6], [4, 9]])
    check(linear_interpolation_extrapolation(df, target), expected)


def test_decreasing_values_with_height():
    # temperature in K: (281-288)/(100-2)*(51-2)+288 = -3.5+288 = 284.5
    df = make_df([2, 100], [[288, 281]])
    check(linear_interpolation_extrapolation(df, 51), [284.5])


def test_column_order_does_not_matter():
    # (6-3)/(80-10)*(45-10)+3 = 4.5
    df = make_df([80, 10], [[6, 3]])
    check(linear_interpolation_extrapolation(df, 45), [4.5])


def test_non_integer_heights():
    # (7-5)/(12.5-2.5)*(10-2.5)+5 = 0.2*7.5+5 = 6.5
    df = make_df([2.5, 12.5], [[5, 7]])
    check(linear_interpolation_extrapolation(df, 10.0), [6.5])


@pytest.mark.parametrize(
    "target, expected",
    [
        # closest 10, 40: (5-2)/30*(20-10)+2 = 3
        (20, 3.0),
        # closest 100, 160: (20-11)/60*(120-100)+11 = 14
        (120, 14.0),
        # above all, closest 160, 100: (20-11)/60*(190-100)+11 = 24.5
        (190, 24.5),
        # below all, closest 10, 40: (5-2)/30*(4-10)+2 = 1.4
        (4, 1.4),
    ],
)
def test_more_than_two_heights(target, expected):
    df = make_df([10, 40, 100, 160], [[2, 5, 11, 20]])
    check(linear_interpolation_extrapolation(df, target), [expected])


def test_closest_heights_need_not_bracket_target():
    # distances from 70: 80 -> 10, 90 -> 20, 10 -> 60, so use 80 and 90
    # (12-8)/(90-80)*(70-80)+8 = 4
    df = make_df([10, 80, 90], [[1, 8, 12]])
    check(linear_interpolation_extrapolation(df, 70), [4.0])


def test_more_than_two_unsorted_columns():
    # closest to 50 are 40 and 80: (13-5)/40*(50-40)+5 = 7
    df = make_df([80, 10, 40], [[13, 2, 5]])
    check(linear_interpolation_extrapolation(df, 50), [7.0])


def test_input_is_not_modified():
    df = make_df([10, 80], [[3, 6], [4, 6]])
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


# LOOKS WRONG: the example reads the result with `[0]`, I would expect `.iloc[0]`, because the result of a time series input has a DatetimeIndex and positional `[]` access is deprecated in pandas 2 and fails in pandas 3.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2 and rejected in pandas 3.
