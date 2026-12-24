import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(data):
    """Build a DataFrame from a {height: values} mapping."""
    n_rows = len(next(iter(data.values())))
    index = pd.date_range("2012-01-01", periods=n_rows, freq="D")
    return pd.DataFrame(data, index=index)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-10, atol=1e-12
    )


def test_interpolation_between_two_heights():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: (6 - 3) / (80 - 10) * (45 - 10) + 3 = 4.5
    # row 1: (6 - 4) / (80 - 10) * (45 - 10) + 4 = 5.0
    check(linear_interpolation_extrapolation(df, 45), [4.5, 5.0])


def test_extrapolation_above_highest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: 3 / 70 * 90 + 3 = 48 / 7
    # row 1: 2 / 70 * 90 + 4 = 46 / 7
    check(linear_interpolation_extrapolation(df, 100), [48 / 7, 46 / 7])


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: 3 / 70 * (5 - 10) + 3 = 39 / 14
    # row 1: 2 / 70 * (5 - 10) + 4 = 27 / 7
    check(linear_interpolation_extrapolation(df, 5), [39 / 14, 27 / 7])


@pytest.mark.parametrize(
    "target, expected",
    [
        (10, [3.0, 4.0]),  # (f2 - f1) / 70 * 0 + f1 = f1
        (80, [6.0, 6.0]),  # (f2 - f1) / 70 * 70 + f1 = f2
    ],
)
def test_target_equal_to_given_height_returns_given_values(target, expected):
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    check(linear_interpolation_extrapolation(df, target), expected)


def test_decreasing_values_with_height():
    df = make_df({2: [280.0], 10: [276.0]})
    # (276 - 280) / (10 - 2) * (100 - 2) + 280 = -0.5 * 98 + 280 = 231
    check(linear_interpolation_extrapolation(df, 100), [231.0])


def test_column_order_does_not_matter():
    df = make_df({80: [6.0, 6.0], 10: [3.0, 4.0]})
    # row 0: 3 / 70 * 35 + 3 = 4.5
    # row 1: 2 / 70 * 35 + 4 = 5.0
    check(linear_interpolation_extrapolation(df, 45), [4.5, 5.0])


def test_non_integer_heights():
    df = make_df({2.5: [1.0], 12.5: [6.0]})
    # (6 - 1) / (12.5 - 2.5) * (7.5 - 2.5) + 1 = 0.5 * 5 + 1 = 3.5
    check(linear_interpolation_extrapolation(df, 7.5), [3.5])


@pytest.mark.parametrize(
    "target, expected",
    [
        # closest: 80 and 10: (9 - 2) / 70 * (50 - 10) + 2 = 6
        (50, 6.0),
        # closest: 200 and 80: (11 - 9) / 120 * (150 - 80) + 9 = 61 / 6
        (150, 61 / 6),
        # closest: 10 and 80: (9 - 2) / 70 * (2 - 10) + 2 = 1.2
        (2, 1.2),
        # closest: 200 and 80: (11 - 9) / 120 * (260 - 80) + 9 = 12
        (260, 12.0),
    ],
)
def test_three_heights_uses_two_closest(target, expected):
    df = make_df({10: [2.0], 80: [9.0], 200: [11.0]})
    check(linear_interpolation_extrapolation(df, target), [expected])


def test_two_closest_heights_need_not_bracket_target():
    df = make_df({10: [1.0], 80: [5.0], 90: [6.0], 200: [30.0]})
    # closest to 100 are 90 (distance 10) and 80 (distance 20):
    # (6 - 5) / (90 - 80) * (100 - 80) + 5 = 7
    check(linear_interpolation_extrapolation(df, 100), [7.0])


def test_two_closest_heights_with_unsorted_columns():
    df = make_df({200: [11.0], 10: [2.0], 80: [9.0]})
    # closest to 50 are 80 and 10: (9 - 2) / 70 * 40 + 2 = 6
    check(linear_interpolation_extrapolation(df, 50), [6.0])


def test_returns_series_with_same_index():
    df = make_df({10: [3.0, 4.0, 5.0], 80: [6.0, 6.0, 5.0]})
    result = linear_interpolation_extrapolation(df, 45)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, df.index)
    # (3 + 6) / 2 = 4.5, (4 + 6) / 2 = 5, (5 + 5) / 2 = 5 (45 is the midpoint)
    check(result, [4.5, 5.0, 5.0])


def test_input_dataframe_is_not_modified():
    df = make_df({80: [6.0, 6.0], 10: [3.0, 4.0]})
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


# LOOKS WRONG: the example takes `[0]` from a date-indexed Series, I would expect `.iloc[0]`, because integer keys as positions are deprecated in pandas 2 and treated as labels in pandas 3.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2 and rejected in pandas 3.

# NOT SETTLED: with more than two heights and a missing value at one of the two closest, should the result be NaN or should the next closest height with data be used?
