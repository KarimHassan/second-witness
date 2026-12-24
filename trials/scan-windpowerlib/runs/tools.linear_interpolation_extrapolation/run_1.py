import numpy as np
import pandas as pd  # needed only because the function takes a DataFrame
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(columns):
    index = pd.date_range("2012-01-01", periods=2, freq="D")
    return pd.DataFrame(
        {height: np.array(values, dtype=float) for height, values in columns.items()},
        index=index,
    )


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_extrapolation_above_highest_height():
    df = make_df({10: [3, 4], 80: [6, 6]})
    expected = [
        48 / 7,  # (6-3)/(80-10)*(100-10)+3 = 270/70+3
        46 / 7,  # (6-4)/(80-10)*(100-10)+4 = 180/70+4
    ]
    check(linear_interpolation_extrapolation(df, 100), expected)


def test_interpolation_between_two_heights():
    df = make_df({10: [3, 4], 80: [6, 6]})
    expected = [
        4.5,  # 3/70*35+3
        5.0,  # 2/70*35+4
    ]
    check(linear_interpolation_extrapolation(df, 45), expected)


def test_extrapolation_below_lowest_height():
    df = make_df({10: [3, 4], 80: [6, 6]})
    expected = [
        2.7,  # 3/70*(3-10)+3 = -0.3+3
        3.8,  # 2/70*(3-10)+4 = -0.2+4
    ]
    check(linear_interpolation_extrapolation(df, 3), expected)


@pytest.mark.parametrize(
    "target, expected",
    [
        (10, [3.0, 4.0]),  # slope*(10-10)+f(10) = f(10)
        (80, [6.0, 6.0]),  # slope*(80-10)+f(10) = f(80)
    ],
)
def test_target_at_known_height_returns_known_value(target, expected):
    df = make_df({10: [3, 4], 80: [6, 6]})
    check(linear_interpolation_extrapolation(df, target), expected)


def test_decreasing_profile_with_non_integer_target():
    df = make_df({2: [280.0, 290.0], 10: [279.2, 289.2]})
    expected = [
        270.15,  # (279.2-280)/8*(100.5-2)+280 = -0.1*98.5+280
        280.15,  # -0.1*98.5+290
    ]
    check(linear_interpolation_extrapolation(df, 100.5), expected)


def test_column_order_does_not_change_result():
    df = make_df({80: [6, 6], 10: [3, 4]})
    expected = [
        48 / 7,  # 3/70*90+3
        46 / 7,  # 2/70*90+4
    ]
    check(linear_interpolation_extrapolation(df, 100), expected)


def test_three_heights_uses_upper_pair_when_closest():
    df = make_df({10: [3, 3], 80: [6, 7], 200: [12, 10]})
    # distances from 150: 140, 70, 50 -> heights 80 and 200
    expected = [
        9.5,  # (12-6)/120*70+6
        8.75,  # (10-7)/120*70+7
    ]
    check(linear_interpolation_extrapolation(df, 150), expected)


def test_three_heights_uses_lower_pair_when_closest():
    df = make_df({200: [12, 10], 10: [3, 3], 80: [6, 7]})
    # distances from 30: 170, 20, 50 -> heights 10 and 80
    expected = [
        27 / 7,  # (6-3)/70*20+3
        29 / 7,  # (7-3)/70*20+3
    ]
    check(linear_interpolation_extrapolation(df, 30), expected)


def test_closest_heights_are_used_even_if_they_do_not_bracket_target():
    df = make_df({10: [3, 3], 80: [6, 7], 200: [12, 10]})
    # distances from 100: 90, 20, 100 -> heights 10 and 80, as documented
    expected = [
        48 / 7,  # (6-3)/70*90+3
        57 / 7,  # (7-3)/70*90+3
    ]
    check(linear_interpolation_extrapolation(df, 100), expected)


def test_four_heights_uses_two_closest():
    df = make_df({10: [2, 1], 50: [7, 5], 100: [8, 9], 200: [15, 16]})
    # distances from 120: 110, 70, 20, 80 -> heights 50 and 100
    expected = [
        8.4,  # (8-7)/50*70+7
        10.6,  # (9-5)/50*70+5
    ]
    check(linear_interpolation_extrapolation(df, 120), expected)


def test_returns_series_with_input_index():
    df = make_df({10: [3, 4], 80: [6, 6]})
    result = linear_interpolation_extrapolation(df, 100)
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, df.index)


def test_input_dataframe_is_not_modified():
    df = make_df({80: [6, 6], 10: [3, 4], 200: [9, 9]})
    original = df.copy()
    linear_interpolation_extrapolation(df, 100)
    pd.testing.assert_frame_equal(df, original)


# LOOKS WRONG: "the two closest heights are used", I would expect the bracketing pair when one exists, because with heights 10, 80, 200 and target 100 the stated rule extrapolates from 10 and 80 although 80 and 200 enclose the target.
# LOOKS WRONG: the example takes `[0]` from a date-indexed Series, I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and fails in pandas 3.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
# LOOKS WRONG: the task says the documentation cites the source paper, I would expect a reference in the Notes, but only the equation is given.
