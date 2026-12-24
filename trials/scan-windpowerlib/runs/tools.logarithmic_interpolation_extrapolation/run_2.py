import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import logarithmic_interpolation_extrapolation


def _frame(data):
    index = pd.date_range("2020-01-01", periods=len(next(iter(data.values()))), freq="h")
    return pd.DataFrame(data, index=index)


def _check(result, df, expected):
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)
    np.testing.assert_allclose(
        result.to_numpy(dtype=float), expected, rtol=1e-8, atol=1e-10
    )


def test_interpolation_at_geometric_mean_height():
    df = _frame({10: [5.0, 8.0], 40: [7.0, 4.0]})
    # weight = ln(20/10) / ln(40/10) = 0.5
    # row 0: 5 + 0.5 * (7 - 5) = 6
    # row 1: 8 + 0.5 * (4 - 8) = 6
    _check(logarithmic_interpolation_extrapolation(df, 20), df, [6.0, 6.0])


def test_extrapolation_above():
    df = _frame({10: [5.0, 8.0], 40: [7.0, 4.0]})
    # weight = ln(160/10) / ln(40/10) = 2
    # row 0: 5 + 2 * 2 = 9
    # row 1: 8 + 2 * (-4) = 0
    _check(logarithmic_interpolation_extrapolation(df, 160), df, [9.0, 0.0])


def test_extrapolation_below():
    df = _frame({10: [5.0, 8.0], 40: [7.0, 4.0]})
    # weight = ln(5/10) / ln(40/10) = -0.5
    # row 0: 5 - 0.5 * 2 = 4
    # row 1: 8 - 0.5 * (-4) = 10
    _check(logarithmic_interpolation_extrapolation(df, 5), df, [4.0, 10.0])


def test_non_trivial_log_ratio():
    df = _frame({10: [5.0], 80: [8.0]})
    # 5 + 3 * ln(100/10) / ln(80/10) = 5 + log2(10) = 8.32192809489
    _check(logarithmic_interpolation_extrapolation(df, 100), df, [8.32192809489])


@pytest.mark.parametrize("height, expected", [(10, [5.0, 8.0]), (40, [7.0, 4.0])])
def test_reproduces_values_at_given_heights(height, expected):
    df = _frame({10: [5.0, 8.0], 40: [7.0, 4.0]})
    # at x = x1 the equation gives f(x1), at x = x2 it gives f(x2)
    _check(logarithmic_interpolation_extrapolation(df, height), df, expected)


def test_column_order_does_not_matter():
    df = _frame({40: [7.0], 10: [5.0]})
    # 5 + 2 * ln(160/10) / ln(40/10) = 5 + 2 * 2 = 9
    _check(logarithmic_interpolation_extrapolation(df, 160), df, [9.0])


def test_float_heights():
    df = _frame({10.0: [5.0], 40.0: [7.0]})
    # 5 + 0.5 * 2 = 6
    _check(logarithmic_interpolation_extrapolation(df, 20.0), df, [6.0])


def test_constant_profile_stays_constant():
    df = _frame({10: [6.5, 0.0], 80: [6.5, 0.0]})
    # f(x2) - f(x1) = 0, so f(x) = f(x1)
    _check(logarithmic_interpolation_extrapolation(df, 135), df, [6.5, 0.0])


def test_recovers_logarithmic_wind_profile():
    df = _frame({h: [2.0 * np.log(h / 0.1)] for h in (10, 80)})
    # a profile linear in ln(h) is reproduced exactly: 2 * ln(120 / 0.1)
    _check(
        logarithmic_interpolation_extrapolation(df, 120),
        df,
        [2.0 * np.log(120 / 0.1)],
    )


@pytest.mark.parametrize(
    "height, expected",
    [
        # uses 10 and 40: 3 + 4 * ln(2) / ln(4) = 5
        (20, 5.0),
        # uses 40 and 160: 7 + 1 * ln(120/40) / ln(4) = 7.79248125036
        (120, 7.79248125036),
        # uses 40 and 160: 7 + 1 * ln(200/40) / ln(4) = 8.16096404744
        (200, 8.16096404744),
    ],
)
def test_uses_two_closest_of_three_heights(height, expected):
    df = _frame({160: [8.0], 10: [3.0], 40: [7.0]})
    _check(logarithmic_interpolation_extrapolation(df, height), df, [expected])


def test_two_closest_heights_on_same_side_of_target():
    df = _frame({10: [2.0], 80: [6.0], 100: [7.0]})
    # closest to 70 are 80 and 100:
    # 6 + 1 * ln(70/80) / ln(100/80)
    # = 6 - 0.133531392625 / 0.223143551314 = 5.40158973
    _check(logarithmic_interpolation_extrapolation(df, 70), df, [5.40158973])


def test_input_frame_is_not_modified():
    df = _frame({40: [7.0], 10: [5.0], 160: [8.0]})
    original = df.copy()
    logarithmic_interpolation_extrapolation(df, 20)
    pd.testing.assert_frame_equal(df, original)


# NOT SETTLED: with more than two heights, "closest" could mean distance in metres or in ln(height) (e.g. heights 2, 10, 100 and target 40 give different pairs); which distance is intended?
