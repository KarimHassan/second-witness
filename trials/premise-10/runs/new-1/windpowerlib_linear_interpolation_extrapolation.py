import numpy as np
import pandas as pd  # needed in addition to numpy: the input must be a DataFrame
import pytest

from windpowerlib.tools import linear_interpolation_extrapolation


def _frame(data, heights):
    index = pd.date_range("2012-01-01", periods=len(data), freq="h")
    return pd.DataFrame(np.array(data, dtype=float), index=index, columns=heights)


def _check(df, target, expected):
    result = linear_interpolation_extrapolation(df, target)
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=1e-12, atol=1e-12
    )


def test_documented_example_extrapolates_above():
    df = _frame([[3, 6], [4, 6]], [10, 80])
    expected = [
        3 + 27 / 7,  # (6-3)/(80-10)*(100-10)+3 = 6.857142...
        4 + 18 / 7,  # (6-4)/(80-10)*(100-10)+4 = 6.571428...
    ]
    _check(df, 100, expected)


def test_interpolation_between_two_heights():
    df = _frame([[3, 10], [4, 18]], [10, 80])
    expected = [
        6.0,   # (10-3)/70*(40-10)+3 = 3+3
        10.0,  # (18-4)/70*(40-10)+4 = 6+4
    ]
    _check(df, 40, expected)


def test_extrapolation_below_lowest_height():
    df = _frame([[5, 12]], [10, 80])
    expected = [4.5]  # (12-5)/70*(5-10)+5 = 5-0.5
    _check(df, 5, expected)


def test_decreasing_values_such_as_temperature():
    df = _frame([[280.0, 279.5], [270.0, 269.0]], [2, 10])
    expected = [
        274.375,  # (279.5-280)/8*(92-2)+280 = 280-5.625
        258.75,   # (269-270)/8*(92-2)+270 = 270-11.25
    ]
    _check(df, 92, expected)


@pytest.mark.parametrize(
    "target, expected",
    [
        (10, [3.0, 4.0]),  # x = x1, so f(x) = f(x1)
        (80, [6.0, 9.0]),  # x = x2, so f(x) = f(x2)
    ],
)
def test_target_at_measured_height(target, expected):
    df = _frame([[3, 6], [4, 9]], [10, 80])
    _check(df, target, expected)


def test_column_order_does_not_matter():
    df = _frame([[10, 3]], [80, 10])
    expected = [6.0]  # (10-3)/70*(40-10)+3
    _check(df, 40, expected)


def test_non_integer_heights_and_target():
    df = _frame([[2, 5]], [2.5, 10.0])
    expected = [3.5]  # (5-2)/7.5*(6.25-2.5)+2 = 2+1.5
    _check(df, 6.25, expected)


def test_three_heights_uses_bracketing_closest_pair():
    df = _frame([[100, 5, 9]], [200, 10, 50])
    # distances from 40: 50 -> 10, 10 -> 30, 200 -> 160
    expected = [8.0]  # (9-5)/40*(40-10)+5
    _check(df, 40, expected)


def test_closest_pair_on_same_side_of_target():
    df = _frame([[1, 10, 12]], [10, 80, 90])
    # distances from 70: 80 -> 10, 90 -> 20, 10 -> 60
    expected = [8.0]  # (12-10)/10*(70-80)+10
    _check(df, 70, expected)


def test_extrapolation_above_uses_two_highest():
    df = _frame([[1, 6, 8]], [10, 50, 100])
    expected = [10.0]  # (8-6)/50*(150-50)+6
    _check(df, 150, expected)


def test_extrapolation_below_uses_two_lowest():
    df = _frame([[30, 7, 4]], [100, 50, 20])
    expected = [3.0]  # (7-4)/30*(10-20)+4
    _check(df, 10, expected)


# LOOKS WRONG: the example takes `[0]` from a Series with a DatetimeIndex, I would expect `.iloc[0]`, because positional fallback is deprecated in pandas 2.x and removed in 3.0.
# LOOKS WRONG: the example uses `freq='H'`, I would expect `freq='h'`, because the uppercase alias is deprecated since pandas 2.2.
# LOOKS WRONG: the docstring with `\frac` and `\cdot` is shown without an `r` prefix, I would expect `r"""`, because `\f` becomes a form feed and `\c` is an invalid escape.

# NOT SETTLED: with three or more heights, two can be equally far from the target and compete for second closest (heights 40, 60, 100, target 70); which one should be used?
# NOT SETTLED: a time step can be NaN at one of the closest heights while another height has data; should the result be NaN, or should that row use the other height?
