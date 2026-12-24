import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(columns):
    """Build a two-step time series from a {height: values} mapping."""
    index = pd.date_range("2012-01-01", periods=2, freq="D")
    return pd.DataFrame(columns, index=index)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_extrapolation_above_highest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    result = linear_interpolation_extrapolation(df, 100)
    # (6 - 3) / (80 - 10) * (100 - 10) + 3 = 3 + 270/70 = 48/7
    # (6 - 4) / (80 - 10) * (100 - 10) + 4 = 4 + 180/70 = 46/7
    check(result, [48 / 7, 46 / 7])


def test_interpolation_between_two_heights():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    result = linear_interpolation_extrapolation(df, 45)
    # 3 / 70 * 35 + 3 = 4.5
    # 2 / 70 * 35 + 4 = 5.0
    check(result, [4.5, 5.0])


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    result = linear_interpolation_extrapolation(df, 2)
    # 3 / 70 * (2 - 10) + 3 = 3 - 24/70 = 93/35
    # 2 / 70 * (2 - 10) + 4 = 4 - 16/70 = 132/35
    check(result, [93 / 35, 132 / 35])


@pytest.mark.parametrize(
    "height, expected",
    [
        (10, [3.0, 4.0]),  # f(x1) is returned at x = x1
        (80, [6.0, 7.0]),  # f(x2) is returned at x = x2
    ],
)
def test_target_equal_to_given_height(height, expected):
    df = make_df({10: [3.0, 4.0], 80: [6.0, 7.0]})
    check(linear_interpolation_extrapolation(df, height), expected)


def test_decreasing_values_with_height():
    df = make_df({2: [280.0, 290.0], 10: [279.0, 288.0]})
    result = linear_interpolation_extrapolation(df, 100)
    # (279 - 280) / 8 * 98 + 280 = 280 - 12.25 = 267.75
    # (288 - 290) / 8 * 98 + 290 = 290 - 24.5 = 265.5
    check(result, [267.75, 265.5])


def test_non_integer_heights():
    df = make_df({10.5: [2.0, 5.0], 20.5: [4.0, 4.0]})
    result = linear_interpolation_extrapolation(df, 13.0)
    # (4 - 2) / 10 * 2.5 + 2 = 2.5
    # (4 - 5) / 10 * 2.5 + 5 = 4.75
    check(result, [2.5, 4.75])


@pytest.mark.parametrize(
    "height, expected",
    [
        # closest 10 and 80: 7/70 * (20 - 10) + 2 = 3; 14/70 * 10 + 1 = 3
        (20, [3.0, 3.0]),
        # closest 80 and 120: 2/40 * (100 - 80) + 9 = 10; 8/40 * 20 + 15 = 19
        (100, [10.0, 19.0]),
        # closest 80 and 120: 2/40 * (150 - 80) + 9 = 12.5; 8/40 * 70 + 15 = 29
        (150, [12.5, 29.0]),
        # closest 10 and 80: 7/70 * (5 - 10) + 2 = 1.5; 14/70 * (-5) + 1 = 0
        (5, [1.5, 0.0]),
    ],
)
def test_three_heights_uses_two_closest(height, expected):
    df = make_df({10: [2.0, 1.0], 80: [9.0, 15.0], 120: [11.0, 23.0]})
    check(linear_interpolation_extrapolation(df, height), expected)


def test_two_closest_need_not_bracket_target():
    df = make_df({10: [2.0, 1.0], 80: [9.0, 15.0], 100: [11.0, 23.0]})
    result = linear_interpolation_extrapolation(df, 70)
    # distances: 80 -> 10, 100 -> 30, 10 -> 60, so use 80 and 100
    # (11 - 9) / 20 * (70 - 80) + 9 = 8
    # (23 - 15) / 20 * (70 - 80) + 15 = 11
    check(result, [8.0, 11.0])


def test_column_order_does_not_matter():
    df = make_df({120: [11.0, 23.0], 10: [2.0, 1.0], 80: [9.0, 15.0]})
    result = linear_interpolation_extrapolation(df, 100)
    # closest 80 and 120: 2/40 * 20 + 9 = 10; 8/40 * 20 + 15 = 19
    check(result, [10.0, 19.0])


def test_returns_series_with_input_index():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    result = linear_interpolation_extrapolation(df, 45)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, df.index)


def test_input_dataframe_is_not_modified():
    df = make_df({80: [6.0, 6.0], 10: [3.0, 4.0]})
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


# LOOKS WRONG: the example indexes the returned time series with `[0]`, I would expect `.iloc[0]`, because integer-key positional access on a DatetimeIndex Series is deprecated in pandas 2.x.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.

# NOT SETTLED: with three or more heights, two can be equally close as the second choice (e.g. heights 30, 40, 70 and target 50); which one should be used?
