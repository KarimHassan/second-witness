import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(columns):
    """Build a time series DataFrame from a {height: values} mapping."""
    length = len(next(iter(columns.values())))
    index = pd.date_range("2012-01-01", periods=length, freq="D")
    return pd.DataFrame(columns, index=index)


def check(result, df, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_documented_example_extrapolates_above():
    df = make_df({10: [3, 4], 80: [6, 6]})
    expected = [
        48 / 7,  # (6 - 3) / (80 - 10) * (100 - 10) + 3 = 48/7
        46 / 7,  # (6 - 4) / (80 - 10) * (100 - 10) + 4 = 46/7
    ]
    check(linear_interpolation_extrapolation(df, 100), df, expected)


def test_interpolation_between_two_heights():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    expected = [
        4.5,  # 3 / 70 * (45 - 10) + 3 = 4.5
        5.0,  # 2 / 70 * (45 - 10) + 4 = 5.0
    ]
    check(linear_interpolation_extrapolation(df, 45), df, expected)


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    expected = [
        2.7,  # 3 / 70 * (3 - 10) + 3 = 2.7
        3.8,  # 2 / 70 * (3 - 10) + 4 = 3.8
    ]
    check(linear_interpolation_extrapolation(df, 3), df, expected)


def test_decreasing_profile():
    df = make_df({2: [282.0], 10: [281.0]})
    # (281 - 282) / (10 - 2) * (100 - 2) + 282 = 269.75
    check(linear_interpolation_extrapolation(df, 100), df, [269.75])


@pytest.mark.parametrize(
    "target, expected",
    [
        (10, [3.0, 4.0]),  # equals the values given at 10 m
        (80, [6.0, 5.0]),  # equals the values given at 80 m
    ],
)
def test_target_equal_to_given_height(target, expected):
    df = make_df({10: [3.0, 4.0], 80: [6.0, 5.0]})
    check(linear_interpolation_extrapolation(df, target), df, expected)


@pytest.mark.parametrize(
    "target, expected",
    [
        # closest 80 and 120: (17 - 9) / 40 * (100 - 80) + 9 = 13
        (100, 13.0),
        # closest 10 and 80: (9 - 2) / 70 * (20 - 10) + 2 = 3
        (20, 3.0),
        # closest 120 and 80: (17 - 9) / 40 * (150 - 80) + 9 = 23
        (150, 23.0),
        # closest 10 and 80: (9 - 2) / 70 * (0.5 - 10) + 2 = 1.05
        (0.5, 1.05),
    ],
)
def test_three_heights_uses_two_closest(target, expected):
    df = make_df({10: [2.0], 80: [9.0], 120: [17.0]})
    check(linear_interpolation_extrapolation(df, target), df, [expected])


def test_two_closest_heights_on_same_side_of_target():
    df = make_df({10: [1.0], 80: [8.0], 90: [10.0]})
    # closest 80 and 90: (10 - 8) / (90 - 80) * (70 - 80) + 8 = 6
    check(linear_interpolation_extrapolation(df, 70), df, [6.0])


def test_column_order_does_not_matter():
    df = make_df({120: [17.0], 10: [2.0], 80: [9.0]})
    # closest 80 and 120: (17 - 9) / 40 * (100 - 80) + 9 = 13
    check(linear_interpolation_extrapolation(df, 100), df, [13.0])


def test_non_integer_heights():
    df = make_df({2.5: [1.0], 12.5: [6.0]})
    # (6 - 1) / (12.5 - 2.5) * (7.5 - 2.5) + 1 = 3.5
    check(linear_interpolation_extrapolation(df, 7.5), df, [3.5])


def test_input_is_not_modified():
    df = make_df({80: [6.0, 6.0], 10: [3.0, 4.0]})
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


# LOOKS WRONG: the summary says it interpolates or extrapolates using the "two closest heights", I would expect bracketing heights when they exist, because with 10, 80 and 90 m and a target of 70 m the stated rule extrapolates from 80 and 90 m although the target is inside the data range.
# LOOKS WRONG: the example takes `[0]` from a Series with a DatetimeIndex, I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and fails in pandas 3.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.

# NOT SETTLED: with three or more heights, two can be equally distant for second closest (40, 50 and 80 m with a target of 60 m); which one should be used?
# NOT SETTLED: if one of the two closest heights has a missing value at some time step and a third height has data, should the result be NaN or use the third height?
