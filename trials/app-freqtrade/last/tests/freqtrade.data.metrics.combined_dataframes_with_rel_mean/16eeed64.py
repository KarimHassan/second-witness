import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import combined_dataframes_with_rel_mean

# A range well outside the data on both sides, so boundary handling is irrelevant.
FROM = pd.Timestamp("2023-01-01", tz="UTC").to_pydatetime()
TO = pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime()


def _frame(close, open_=None):
    dates = pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "date": dates,
            "open": np.array(open_ if open_ is not None else close, dtype=float),
            "close": np.array(close, dtype=float),
        }
    )


def _data():
    return {
        "AAA/USDT": _frame([10, 20, 30], open_=[1, 2, 3]),
        "BBB/USDT": _frame([100, 80, 120], open_=[5, 8, 13]),
        "CCC/USDT": _frame([40, 50, 60], open_=[9, 11, 14]),
    }


def test_returns_dataframe_with_one_row_per_date():
    result = combined_dataframes_with_rel_mean(_data(), FROM, TO)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3  # three shared dates


def test_columns_are_renamed_to_pair_keys():
    result = combined_dataframes_with_rel_mean(_data(), FROM, TO)

    for name in ["AAA/USDT", "BBB/USDT", "CCC/USDT", "mean"]:
        assert name in result.columns


def test_pair_columns_hold_close_by_default():
    result = combined_dataframes_with_rel_mean(_data(), FROM, TO)

    np.testing.assert_allclose(result["AAA/USDT"].to_numpy(), [10, 20, 30])
    np.testing.assert_allclose(result["BBB/USDT"].to_numpy(), [100, 80, 120])
    np.testing.assert_allclose(result["CCC/USDT"].to_numpy(), [40, 50, 60])


def test_mean_is_mean_of_all_pairs():
    result = combined_dataframes_with_rel_mean(_data(), FROM, TO)

    expected = [
        50.0,  # (10 + 100 + 40) / 3 = 150 / 3
        50.0,  # (20 + 80 + 50) / 3 = 150 / 3
        70.0,  # (30 + 120 + 60) / 3 = 210 / 3
    ]
    np.testing.assert_allclose(result["mean"].to_numpy(), expected)


def test_column_argument_selects_source_column():
    result = combined_dataframes_with_rel_mean(_data(), FROM, TO, column="open")

    np.testing.assert_allclose(result["AAA/USDT"].to_numpy(), [1, 2, 3])
    np.testing.assert_allclose(result["BBB/USDT"].to_numpy(), [5, 8, 13])
    np.testing.assert_allclose(result["CCC/USDT"].to_numpy(), [9, 11, 14])
    expected_mean = [
        5.0,  # (1 + 5 + 9) / 3 = 15 / 3
        7.0,  # (2 + 8 + 11) / 3 = 21 / 3
        10.0,  # (3 + 13 + 14) / 3 = 30 / 3
    ]
    np.testing.assert_allclose(result["mean"].to_numpy(), expected_mean)


def test_single_pair_mean_equals_that_pair():
    data = {"AAA/USDT": _frame([3, 7, 5])}

    result = combined_dataframes_with_rel_mean(data, FROM, TO)

    np.testing.assert_allclose(result["AAA/USDT"].to_numpy(), [3, 7, 5])
    # mean of one value is the value itself
    np.testing.assert_allclose(result["mean"].to_numpy(), [3, 7, 5])


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combined_dataframes_with_rel_mean({}, FROM, TO)


# LOOKS WRONG: the function name promises a "rel_mean", but the documentation describes only a plain "mean"; I would expect the relative mean and its calculation to be documented, or the name to drop "rel".
# NOT SETTLED: fromdt and todt are not documented; should they trim the output rows to that date range, or serve some other purpose such as setting the reference point of a relative mean?
# NOT SETTLED: when a pair has no value on some date, should "mean" average only the available pairs, be missing, or use a filled value?
