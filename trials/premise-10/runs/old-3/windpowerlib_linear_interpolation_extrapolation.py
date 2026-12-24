import numpy as np
import pandas as pd  # needed because the function's input is a DataFrame
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(columns):
    """Build a time series DataFrame from a {height: values} mapping."""
    n_rows = len(next(iter(columns.values())))
    index = pd.date_range("2012-01-01", periods=n_rows, freq="D")
    return pd.DataFrame(columns, index=index)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_extrapolation_above_highest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: (6 - 3) / (80 - 10) * (100 - 10) + 3 = 270/70 + 3 = 48/7
    # row 1: (6 - 4) / (80 - 10) * (100 - 10) + 4 = 180/70 + 4 = 46/7
    check(linear_interpolation_extrapolation(df, 100), [48 / 7, 46 / 7])


def test_interpolation_between_two_heights():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: 3 / 70 * (45 - 10) + 3 = 4.5
    # row 1: 2 / 70 * (45 - 10) + 4 = 5.0
    check(linear_interpolation_extrapolation(df, 45), [4.5, 5.0])


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: 3 / 70 * (2 - 10) + 3 = 3 - 24/70 = 93/35
    # row 1: 2 / 70 * (2 - 10) + 4 = 4 - 16/70 = 132/35
    check(linear_interpolation_extrapolation(df, 2), [93 / 35, 132 / 35])


def test_quantity_decreasing_with_height():
    df = make_df({2: [280.0], 10: [279.2]})
    # (279.2 - 280) / (10 - 2) * (100 - 2) + 280 = -0.1 * 98 + 280 = 270.2
    check(linear_interpolation_extrapolation(df, 100), [270.2])


@pytest.mark.parametrize(
    "height, expected",
    [
        (10, [3.0, 4.0]),  # x = x1, so f(x) = f(x1)
        (80, [6.0, 7.0]),  # x = x2, so f(x) = f(x2)
    ],
)
def test_target_at_known_height_returns_known_values(height, expected):
    df = make_df({10: [3.0, 4.0], 80: [6.0, 7.0]})
    check(linear_interpolation_extrapolation(df, height), expected)


def test_non_integer_heights():
    df = make_df({10.5: [2.0], 60.5: [7.0]})
    # (7 - 2) / (60.5 - 10.5) * (30.5 - 10.5) + 2 = 0.1 * 20 + 2 = 4.0
    check(linear_interpolation_extrapolation(df, 30.5), [4.0])


def test_column_order_does_not_matter():
    df = make_df({80: [6.0, 6.0], 10: [3.0, 4.0]})
    # row 0: 3 / 70 * (100 - 10) + 3 = 48/7
    # row 1: 2 / 70 * (100 - 10) + 4 = 46/7
    check(linear_interpolation_extrapolation(df, 100), [48 / 7, 46 / 7])


@pytest.mark.parametrize(
    "height, expected",
    [
        # closest are 10 and 80: 3 / 70 * (20 - 10) + 3 = 24/7
        (20, 24 / 7),
        # closest are 80 and 100: (8 - 6) / 20 * (90 - 80) + 6 = 7
        (90, 7.0),
        # closest are 100 and 200: (20 - 8) / 100 * (150 - 100) + 8 = 14
        (150, 14.0),
        # closest are 100 and 200: 12 / 100 * (250 - 100) + 8 = 26
        (250, 26.0),
    ],
)
def test_two_closest_of_several_unsorted_heights(height, expected):
    df = make_df({200: [20.0], 10: [3.0], 100: [8.0], 80: [6.0]})
    check(linear_interpolation_extrapolation(df, height), [expected])


def test_two_closest_heights_need_not_bracket_target():
    df = make_df({10: [3.0], 80: [6.0], 200: [12.0]})
    # distances from 100: 80 -> 20, 10 -> 90, 200 -> 100, so use 10 and 80
    # 3 / 70 * (100 - 10) + 3 = 48/7 (the bracketing pair 80/200 would give 7)
    check(linear_interpolation_extrapolation(df, 100), [48 / 7])


def test_returns_series_with_input_index():
    df = make_df({10: [3.0, 4.0, 5.0], 80: [6.0, 6.0, 12.0]})
    result = linear_interpolation_extrapolation(df, 45)
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)
    # midpoint of each row: (3+6)/2 = 4.5, (4+6)/2 = 5, (5+12)/2 = 8.5
    check(result, [4.5, 5.0, 8.5])


def test_input_dataframe_is_not_modified():
    df = make_df({80: [6.0], 10: [3.0], 200: [12.0]})
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


def test_documented_example_value():
    df = make_df({10: [3, 4], 80: [6, 6]})
    result = linear_interpolation_extrapolation(df, 100)
    # first value: (6 - 3) / (80 - 10) * (100 - 10) + 3 = 48/7
    assert result.iloc[0] == pytest.approx(48 / 7)


# LOOKS WRONG: the example takes the first value with `[0]` on a date-indexed Series, I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
# LOOKS WRONG: "the two closest heights are used", I would expect the bracketing pair when one exists, because the closest two can force extrapolation (heights 10, 80, 200 at target 100) although interpolation is possible.
