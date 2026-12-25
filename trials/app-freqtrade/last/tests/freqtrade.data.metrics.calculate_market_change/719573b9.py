import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_market_change


def _frame(values, column="close", start="2024-01-01"):
    return pd.DataFrame(
        {
            "date": pd.date_range(start, periods=len(values), freq="D", tz="UTC"),
            column: np.array(values, dtype=float),
        }
    )


def test_single_pair_gain():
    data = {"AAA/USDT": _frame([100, 110, 125])}
    # (125 - 100) / 100 = 0.25
    assert calculate_market_change(data) == pytest.approx(0.25)


def test_single_pair_loss():
    data = {"AAA/USDT": _frame([200, 180, 150])}
    # (150 - 200) / 200 = -0.25
    assert calculate_market_change(data) == pytest.approx(-0.25)


def test_only_first_and_last_values_matter():
    data = {"AAA/USDT": _frame([10, 1000, 1, 12])}
    # (12 - 10) / 10 = 0.2
    assert calculate_market_change(data) == pytest.approx(0.2)


def test_multiple_pairs_are_averaged_with_equal_weight():
    data = {
        "AAA/USDT": _frame([1, 2]),
        "BBB/USDT": _frame([1000, 900]),
        "CCC/USDT": _frame([50, 60]),
    }
    # AAA: (2 - 1) / 1 = 1.0
    # BBB: (900 - 1000) / 1000 = -0.1
    # CCC: (60 - 50) / 50 = 0.2
    # mean: (1.0 - 0.1 + 0.2) / 3 = 1.1 / 3
    assert calculate_market_change(data) == pytest.approx(1.1 / 3)


def test_pairs_with_different_lengths():
    data = {
        "AAA/USDT": _frame([10, 11, 12, 13, 15]),
        "BBB/USDT": _frame([20, 25]),
    }
    # AAA: (15 - 10) / 10 = 0.5
    # BBB: (25 - 20) / 20 = 0.25
    # mean: (0.5 + 0.25) / 2 = 0.375
    assert calculate_market_change(data) == pytest.approx(0.375)


def test_leading_and_trailing_nulls_are_skipped():
    data = {"AAA/USDT": _frame([np.nan, np.nan, 40, 45, 50, np.nan])}
    # first non-null 40, last non-null 50: (50 - 40) / 40 = 0.25
    assert calculate_market_change(data) == pytest.approx(0.25)


def test_nulls_are_skipped_per_pair():
    data = {
        "AAA/USDT": _frame([np.nan, 100, 130]),
        "BBB/USDT": _frame([100, 110, np.nan]),
    }
    # AAA: (130 - 100) / 100 = 0.3
    # BBB: (110 - 100) / 100 = 0.1
    # mean: (0.3 + 0.1) / 2 = 0.2
    assert calculate_market_change(data) == pytest.approx(0.2)


def test_custom_column_is_used():
    df = _frame([100, 200])
    df["open"] = [10.0, 13.0]
    # open: (13 - 10) / 10 = 0.3
    assert calculate_market_change({"AAA/USDT": df}, column="open") == pytest.approx(0.3)


def test_default_column_is_close():
    df = _frame([100, 150])
    df["open"] = [10.0, 90.0]
    # close: (150 - 100) / 100 = 0.5
    assert calculate_market_change({"AAA/USDT": df}) == pytest.approx(0.5)


def test_min_date_excludes_earlier_rows():
    data = {"AAA/USDT": _frame([1, 2, 100, 110, 120])}
    min_date = pd.Timestamp("2024-01-02 12:00", tz="UTC").to_pydatetime()
    # rows from 2024-01-03 onward: (120 - 100) / 100 = 0.2
    assert calculate_market_change(data, min_date=min_date) == pytest.approx(0.2)


def test_min_date_includes_row_on_that_date():
    data = {"AAA/USDT": _frame([1, 100, 110, 130])}
    min_date = pd.Timestamp("2024-01-02", tz="UTC").to_pydatetime()
    # 2024-01-02 is the minimum date considered: (130 - 100) / 100 = 0.3
    assert calculate_market_change(data, min_date=min_date) == pytest.approx(0.3)


def test_min_date_applies_to_every_pair():
    data = {
        "AAA/USDT": _frame([5, 10, 15]),
        "BBB/USDT": _frame([1000, 100, 90]),
    }
    min_date = pd.Timestamp("2024-01-01 12:00", tz="UTC").to_pydatetime()
    # AAA: (15 - 10) / 10 = 0.5
    # BBB: (90 - 100) / 100 = -0.1
    # mean: (0.5 - 0.1) / 2 = 0.2
    assert calculate_market_change(data, min_date=min_date) == pytest.approx(0.2)


def test_min_date_then_first_non_null():
    data = {"AAA/USDT": _frame([1, np.nan, 50, 75])}
    min_date = pd.Timestamp("2024-01-02", tz="UTC").to_pydatetime()
    # first non-null on or after min_date is 50: (75 - 50) / 50 = 0.5
    assert calculate_market_change(data, min_date=min_date) == pytest.approx(0.5)
