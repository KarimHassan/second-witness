import numpy as np
import pandas as pd
import pytest

from windpowerlib.tools import logarithmic_interpolation_extrapolation


def make_df(data):
    index = pd.date_range("2020-01-01", periods=len(next(iter(data.values()))), freq="h")
    return pd.DataFrame(data, index=index)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=1e-10, atol=1e-10
    )


def test_returns_series_with_same_index():
    df = make_df({10: [4.0, 5.0], 100: [6.0, 8.0]})
    result = logarithmic_interpolation_extrapolation(df, 50)
    assert isinstance(result, pd.Series)
    assert result.index.equals(df.index)


def test_interpolation_at_geometric_mean_height():
    df = make_df({10: [4.0, 2.0], 1000: [10.0, 8.0]})
    result = logarithmic_interpolation_extrapolation(df, 100)
    # ln(100) is halfway between ln(10) and ln(1000):
    # (4 + 10) / 2 = 7, (2 + 8) / 2 = 5
    check(result, [7.0, 5.0])


def test_extrapolation_above():
    df = make_df({10: [6.0, 9.0], 100: [9.0, 7.0]})
    result = logarithmic_interpolation_extrapolation(df, 1000)
    # weight = (ln 1000 - ln 10) / (ln 100 - ln 10) = 2
    # 6 + 2 * (9 - 6) = 12, 9 + 2 * (7 - 9) = 5
    check(result, [12.0, 5.0])


def test_extrapolation_below():
    df = make_df({100: [6.0], 1000: [9.0]})
    result = logarithmic_interpolation_extrapolation(df, 10)
    # weight = (ln 10 - ln 100) / (ln 1000 - ln 100) = -1
    # 6 - 1 * (9 - 6) = 3
    check(result, [3.0])


def test_extrapolation_to_hub_height():
    df = make_df({10: [5.0], 80: [8.0]})
    result = logarithmic_interpolation_extrapolation(df, 100)
    # weight = ln(100 / 10) / ln(80 / 10) = 2.302585093 / 2.079441542
    #        = 1.107309365
    # 5 + 3 * 1.107309365 = 8.321928095
    check(result, [8.321928094887362])


@pytest.mark.parametrize("height, expected", [(10, [5.0, 3.0]), (80, [8.0, 2.0])])
def test_target_at_given_height_returns_given_values(height, expected):
    df = make_df({10: [5.0, 3.0], 80: [8.0, 2.0]})
    result = logarithmic_interpolation_extrapolation(df, height)
    # ln(x) = ln(x_i) reduces the equation to f(x_i)
    check(result, expected)


def test_column_order_does_not_matter():
    df = make_df({80: [8.0], 10: [5.0]})
    result = logarithmic_interpolation_extrapolation(df, 100)
    # same points as (10, 5), (80, 8): 5 + 3 * ln(10) / ln(8) = 8.321928095
    check(result, [8.321928094887362])


def test_constant_profile_stays_constant():
    df = make_df({10: [7.5, 0.5], 80: [7.5, 0.5]})
    result = logarithmic_interpolation_extrapolation(df, 135)
    # f2 - f1 = 0, so f(x) = f1
    check(result, [7.5, 0.5])


def test_three_heights_uses_closest_bracketing_pair():
    df = make_df({10: [1.0], 80: [6.0], 120: [7.0]})
    result = logarithmic_interpolation_extrapolation(df, 100)
    # closest heights are 80 and 120
    # 6 + (7 - 6) * ln(100 / 80) / ln(120 / 80)
    # = 6 + 0.223143551 / 0.405465108 = about 6.5503
    check(result, [6.0 + np.log(1.25) / np.log(1.5)])


def test_three_heights_extrapolation_uses_two_highest():
    df = make_df({10: [1.0], 150: [9.0], 80: [8.0]})
    result = logarithmic_interpolation_extrapolation(df, 200)
    # closest heights are 150 and 80
    # 8 + (9 - 8) * ln(200 / 80) / ln(150 / 80)
    # = 8 + 0.916290732 / 0.628608659 = about 9.4576
    check(result, [8.0 + np.log(2.5) / np.log(1.875)])


def test_two_closest_heights_need_not_bracket_target():
    df = make_df({80: [5.0], 90: [6.0], 200: [20.0]})
    result = logarithmic_interpolation_extrapolation(df, 100)
    # closest heights are 90 (distance 10) and 80 (distance 20)
    # 5 + (6 - 5) * ln(100 / 80) / ln(90 / 80)
    # = 5 + 0.223143551 / 0.117783036 = about 6.8945
    check(result, [5.0 + np.log(1.25) / np.log(1.125)])


# NOT SETTLED: "two closest heights" could mean closest in height or in ln(height), which can select different pairs; which distance should be used?
