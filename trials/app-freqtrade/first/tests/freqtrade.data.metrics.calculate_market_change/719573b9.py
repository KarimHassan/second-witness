from datetime import datetime, timezone

import numpy as np
import pandas as pd  # needed because the function's input is a dict of DataFrames
import pytest

from freqtrade.data.metrics import calculate_market_change


def make_df(close, **extra):
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC"),
            "close": close,
            **extra,
        }
    )


def utc(day):
    return datetime(2024, 1, day, tzinfo=timezone.utc)


def test_single_pair_rise():
    data = {"A/USDT": make_df([100.0, 110.0, 125.0])}
    # (125 - 100) / 100 = 0.25
    assert calculate_market_change(data) == pytest.approx(0.25)


def test_single_pair_fall():
    data = {"A/USDT": make_df([200.0, 180.0, 150.0])}
    # (150 - 200) / 200 = -0.25
    assert calculate_market_change(data) == pytest.approx(-0.25)


def test_intermediate_values_do_not_matter():
    data = {"A/USDT": make_df([10.0, 1000.0, 1.0, 12.0])}
    # (12 - 10) / 10 = 0.2
    assert calculate_market_change(data) == pytest.approx(0.2)


def test_pairs_combined_as_arithmetic_mean():
    data = {
        "A/USDT": make_df([10.0, 20.0]),
        "B/USDT": make_df([1000.0, 900.0]),
    }
    # A: (20 - 10) / 10 = 1.0
    # B: (900 - 1000) / 1000 = -0.1
    # mean: (1.0 - 0.1) / 2 = 0.45
    assert calculate_market_change(data) == pytest.approx(0.45)


def test_pairs_with_different_lengths_weighted_equally():
    data = {
        "A/USDT": make_df([100.0, 110.0]),
        "B/USDT": make_df([50.0, 55.0, 60.0, 65.0]),
        "C/USDT": make_df([10.0, 9.0, 4.0]),
    }
    # A: (110 - 100) / 100 = 0.1
    # B: (65 - 50) / 50 = 0.3
    # C: (4 - 10) / 10 = -0.6
    # mean: (0.1 + 0.3 - 0.6) / 3 = -0.2 / 3
    assert calculate_market_change(data) == pytest.approx(-0.2 / 3)


def test_leading_and_trailing_nulls_are_skipped():
    data = {"A/USDT": make_df([np.nan, 40.0, 45.0, 50.0, np.nan])}
    # first non-null 40, last non-null 50: (50 - 40) / 40 = 0.25
    assert calculate_market_change(data) == pytest.approx(0.25)


def test_nulls_are_skipped_separately_for_each_pair():
    data = {
        "A/USDT": make_df([np.nan, 10.0, 15.0]),
        "B/USDT": make_df([20.0, 25.0, np.nan]),
    }
    # A: (15 - 10) / 10 = 0.5
    # B: (25 - 20) / 20 = 0.25
    # mean: (0.5 + 0.25) / 2 = 0.375
    assert calculate_market_change(data) == pytest.approx(0.375)


def test_custom_column_is_used():
    data = {"A/USDT": make_df([1.0, 2.0, 3.0], open=[50.0, 60.0, 40.0])}
    # open: (40 - 50) / 50 = -0.2
    assert calculate_market_change(data, column="open") == pytest.approx(-0.2)


def test_min_date_excludes_earlier_rows():
    data = {"A/USDT": make_df([1.0, 2.0, 100.0, 120.0, 130.0])}
    # min_date falls between Jan 2 and Jan 3, so rows from Jan 3 remain
    # (130 - 100) / 100 = 0.3
    min_date = datetime(2024, 1, 2, 12, tzinfo=timezone.utc)
    assert calculate_market_change(data, min_date=min_date) == pytest.approx(0.3)


def test_min_date_itself_is_included():
    data = {"A/USDT": make_df([1.0, 2.0, 100.0, 120.0, 130.0])}
    # "minimum date to consider" includes Jan 3: (130 - 100) / 100 = 0.3
    assert calculate_market_change(data, min_date=utc(3)) == pytest.approx(0.3)


def test_min_date_applies_to_every_pair():
    data = {
        "A/USDT": make_df([1.0, 10.0, 12.0, 15.0]),
        "B/USDT": make_df([500.0, 40.0, 35.0, 30.0]),
    }
    # from Jan 2
    # A: (15 - 10) / 10 = 0.5
    # B: (30 - 40) / 40 = -0.25
    # mean: (0.5 - 0.25) / 2 = 0.125
    assert calculate_market_change(data, min_date=utc(2)) == pytest.approx(0.125)


def test_min_date_followed_by_null_uses_next_non_null():
    data = {"A/USDT": make_df([1.0, 2.0, np.nan, 80.0, 100.0])}
    # from Jan 3, first non-null is 80: (100 - 80) / 80 = 0.25
    assert calculate_market_change(data, min_date=utc(3)) == pytest.approx(0.25)


# LOOKS WRONG: the task says to use pytest and numpy only, but the signature takes pandas DataFrames, so I also imported pandas (and stdlib datetime) to build the inputs.
# LOOKS WRONG: the docstring says first and last non-null element "of each column", but I would expect "of the chosen column for each pair", since only one `column` is used and results are combined per pair.

# NOT SETTLED: min_date does not say what it is compared with; should it filter on a "date" column (assumed in these tests) or on the DataFrame index?
