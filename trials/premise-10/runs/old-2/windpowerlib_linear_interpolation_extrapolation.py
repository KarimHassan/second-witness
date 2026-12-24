import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(data):
    """Build a DataFrame whose column labels are heights."""
    heights = list(data.keys())
    values = np.column_stack([data[h] for h in heights]).astype(float)
    index = pd.date_range("2012-01-01", periods=values.shape[0], freq="D")
    return pd.DataFrame(values, index=index, columns=heights)


def check(result, df, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_interpolation_between_two_heights():
    df = make_df({10: [3, 4], 80: [6, 6]})
    # (6 - 3) / 70 * (45 - 10) + 3 = 4.5
    # (6 - 4) / 70 * (45 - 10) + 4 = 5.0
    check(linear_interpolation_extrapolation(df, 45), df, [4.5, 5.0])


def test_extrapolation_above_highest_height():
    df = make_df({10: [3, 4], 80: [6, 6]})
    # (6 - 3) / 70 * 90 + 3 = 48 / 7
    # (6 - 4) / 70 * 90 + 4 = 46 / 7
    check(linear_interpolation_extrapolation(df, 100), df, [48 / 7, 46 / 7])


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3, 4], 80: [6, 6]})
    # (6 - 3) / 70 * (-5) + 3 = 39 / 14
    # (6 - 4) / 70 * (-5) + 4 = 27 / 7
    check(linear_interpolation_extrapolation(df, 5), df, [39 / 14, 27 / 7])


def test_decreasing_profile():
    df = make_df({2: [280, 290], 10: [276, 286]})
    # (276 - 280) / 8 * 48 + 280 = 256
    # (286 - 290) / 8 * 48 + 290 = 266
    check(linear_interpolation_extrapolation(df, 50), df, [256, 266])


@pytest.mark.parametrize(
    "target, expected",
    [
        (10, [3, 4]),  # (f2 - f1) / 70 * 0 + f1 = f1
        (80, [6, 6]),  # (f2 - f1) / 70 * 70 + f1 = f2
    ],
)
def test_target_at_known_height(target, expected):
    df = make_df({10: [3, 4], 80: [6, 6]})
    check(linear_interpolation_extrapolation(df, target), df, expected)


def test_column_order_does_not_matter():
    df = make_df({80: [6, 6], 10: [3, 4]})
    # (6 - 3) / 70 * 90 + 3 = 48 / 7
    # (6 - 4) / 70 * 90 + 4 = 46 / 7
    check(linear_interpolation_extrapolation(df, 100), df, [48 / 7, 46 / 7])


def test_float_heights_and_float_target():
    df = make_df({10.5: [2.0], 20.5: [7.0]})
    # (7 - 2) / 10 * (12.5 - 10.5) + 2 = 3
    check(linear_interpolation_extrapolation(df, 12.5), df, [3.0])


@pytest.mark.parametrize(
    "target, expected",
    [
        # closest 80, 120: (11 - 9) / 40 * 20 + 9 = 10
        (100, [10.0]),
        # closest 120, 80: (11 - 9) / 40 * 70 + 9 = 12.5
        (150, [12.5]),
        # closest 10, 80: (9 - 2) / 70 * 10 + 2 = 3
        (20, [3.0]),
    ],
)
def test_three_heights_uses_two_closest(target, expected):
    df = make_df({10: [2], 80: [9], 120: [11]})
    check(linear_interpolation_extrapolation(df, target), df, expected)


def test_two_closest_heights_on_same_side_of_target():
    df = make_df({10: [1], 80: [5], 90: [9]})
    # distances from 70: 60, 10, 20, so 80 and 90 are used
    # (9 - 5) / 10 * (70 - 80) + 5 = 1
    check(linear_interpolation_extrapolation(df, 70), df, [1.0])


def test_documented_example_with_multiindex_columns():
    df = pd.DataFrame(
        np.array([[3, 6], [4, 6]]),
        index=pd.date_range("2012-01-01", periods=2, freq="D"),
        columns=[
            np.array(["wind_speed", "wind_speed"]),
            np.array([10, 80]),
        ],
    )
    result = linear_interpolation_extrapolation(df["wind_speed"], 100)
    # (6 - 3) / (80 - 10) * (100 - 10) + 3 = 48 / 7
    # (6 - 4) / (80 - 10) * (100 - 10) + 4 = 46 / 7
    check(result, df, [48 / 7, 46 / 7])


# LOOKS WRONG: the example takes `[0]` from a Series with a DatetimeIndex, I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and fails in pandas 3.
# LOOKS WRONG: "the two closest heights are used" can extrapolate even when the target is bracketed (heights 10, 80, 90 and target 70), I would expect the bracketing pair for interpolation.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
