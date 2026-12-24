import numpy as np
import pandas as pd  # needed only because the function's input is a DataFrame
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def make_df(columns):
    """Build a time series frame from a {height: values} mapping."""
    n_rows = len(next(iter(columns.values())))
    index = pd.date_range("2012-01-01", periods=n_rows, freq="D")
    return pd.DataFrame(columns, index=index)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_returns_series_with_input_index():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    result = linear_interpolation_extrapolation(df, 45)
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)


def test_interpolation_between_two_heights():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: (6 - 3) / (80 - 10) * (45 - 10) + 3 = 3/70 * 35 + 3 = 4.5
    # row 1: (6 - 4) / 70 * 35 + 4 = 5.0
    check(linear_interpolation_extrapolation(df, 45), [4.5, 5.0])


def test_extrapolation_above_documented_example():
    df = make_df({10: [3, 4], 80: [6, 6]})
    # row 0: (6 - 3) / 70 * (100 - 10) + 3 = 270/70 + 3 = 48/7
    # row 1: (6 - 4) / 70 * 90 + 4 = 180/70 + 4 = 46/7
    check(linear_interpolation_extrapolation(df, 100), [48 / 7, 46 / 7])


def test_extrapolation_below():
    df = make_df({10: [3.0, 4.0], 80: [6.0, 6.0]})
    # row 0: 3/70 * (2 - 10) + 3 = -24/70 + 3 = 93/35
    # row 1: 2/70 * (2 - 10) + 4 = -16/70 + 4 = 132/35
    check(linear_interpolation_extrapolation(df, 2), [93 / 35, 132 / 35])


def test_decreasing_profile():
    df = make_df({10: [288.0], 100: [282.0]})
    # (282 - 288) / (100 - 10) * (130 - 10) + 288 = -6/90 * 120 + 288 = 280
    check(linear_interpolation_extrapolation(df, 130), [280.0])


@pytest.mark.parametrize(
    "height, expected",
    [
        # at x1: slope * 0 + 3 = 3
        (10, 3.0),
        # at x2: 3/70 * 70 + 3 = 6
        (80, 6.0),
    ],
)
def test_target_at_given_height(height, expected):
    df = make_df({10: [3.0], 80: [6.0]})
    check(linear_interpolation_extrapolation(df, height), [expected])


@pytest.mark.parametrize(
    "height, expected",
    [
        # closest 80 and 120: (10 - 6) / 40 * (100 - 80) + 6 = 8
        (100, 8.0),
        # closest 120 and 80: 4/40 * (150 - 80) + 6 = 13
        (150, 13.0),
        # closest 10 and 80: 3/70 * (5 - 10) + 3 = 39/14
        (5, 39 / 14),
        # closest 10 and 80: 3/70 * (30 - 10) + 3 = 27/7
        (30, 27 / 7),
    ],
)
def test_uses_two_closest_of_three_heights(height, expected):
    df = make_df({10: [3.0], 80: [6.0], 120: [10.0]})
    check(linear_interpolation_extrapolation(df, height), [expected])


def test_closest_heights_need_not_bracket_target():
    df = make_df({10: [3.0], 80: [6.0], 200: [12.0]})
    # distances from 100 m: 90, 20, 100, so the two closest are 80 and 10
    # 3/70 * (100 - 10) + 3 = 48/7 (bracketing 80 and 200 would give 7)
    check(linear_interpolation_extrapolation(df, 100), [48 / 7])


def test_column_order_does_not_matter():
    df = make_df({120: [10.0], 10: [3.0], 80: [6.0]})
    # closest 80 and 120: 4/40 * (100 - 80) + 6 = 8
    check(linear_interpolation_extrapolation(df, 100), [8.0])


# LOOKS WRONG: "the two closest heights are used" means heights 10, 80, 200 m with target 100 m extrapolate from 10 and 80 m, whereas I would expect interpolation between the bracketing 80 and 200 m, as the data there surround the target.
# LOOKS WRONG: the example takes the first value with `[0]` on a date-indexed Series, whereas I would expect `.iloc[0]`, because positional lookup through `[]` is deprecated in pandas 2 and removed in pandas 3.
# LOOKS WRONG: the example uses `freq='H'`, whereas I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
# LOOKS WRONG: the docstring containing `\frac` and `\cdot` is shown without an `r` prefix, whereas I would expect a raw string, because Python reads `\f` as a form feed and `\c` is an invalid escape.
# LOOKS WRONG: the documentation is said to cite the source paper, but the text given contains no citation, so I would expect a reference for the method.
# NOT SETTLED: with heights 80, 90, 120 m and target 100 m, 80 and 120 m tie as second closest; which should be used?
# NOT SETTLED: with more than two heights and a missing value at one of the closest, should the result be NaN or be computed from the next closest height?
