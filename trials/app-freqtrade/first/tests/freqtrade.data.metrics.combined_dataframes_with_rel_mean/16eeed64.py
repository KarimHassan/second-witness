# pandas is imported only because the function's inputs must be DataFrames.
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import combined_dataframes_with_rel_mean


# The range is much wider than the data, so no expected value depends on boundary handling.
FROMDT = datetime(2023, 1, 1, tzinfo=timezone.utc)
TODT = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _frame(close, open_=None):
    dates = pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "date": dates,
            "open": np.array(close if open_ is None else open_, dtype=float),
            "close": np.array(close, dtype=float),
        }
    )


def _data():
    return {
        "AAA/USDT": _frame([10, 20, 30], open_=[1, 2, 3]),
        "BBB/USDT": _frame([2, 4, 9], open_=[5, 7, 11]),
        "CCC/USDT": _frame([3, 6, 3], open_=[6, 9, 10]),
    }


def test_columns_are_named_after_dict_keys_and_mean():
    result = combined_dataframes_with_rel_mean(_data(), FROMDT, TODT)

    for name in ["AAA/USDT", "BBB/USDT", "CCC/USDT", "mean"]:
        assert name in result.columns
    assert len(result) == 3


def test_pair_columns_hold_close_by_default():
    result = combined_dataframes_with_rel_mean(_data(), FROMDT, TODT)

    np.testing.assert_allclose(result["AAA/USDT"].to_numpy(), [10, 20, 30])
    np.testing.assert_allclose(result["BBB/USDT"].to_numpy(), [2, 4, 9])
    np.testing.assert_allclose(result["CCC/USDT"].to_numpy(), [3, 6, 3])


def test_mean_is_arithmetic_mean_of_all_pairs():
    result = combined_dataframes_with_rel_mean(_data(), FROMDT, TODT)

    expected = [
        5.0,   # (10 + 2 + 3) / 3 = 15 / 3
        10.0,  # (20 + 4 + 6) / 3 = 30 / 3
        14.0,  # (30 + 9 + 3) / 3 = 42 / 3
    ]
    np.testing.assert_allclose(result["mean"].to_numpy(), expected)


def test_column_argument_selects_source_column():
    result = combined_dataframes_with_rel_mean(_data(), FROMDT, TODT, column="open")

    np.testing.assert_allclose(result["AAA/USDT"].to_numpy(), [1, 2, 3])
    np.testing.assert_allclose(result["BBB/USDT"].to_numpy(), [5, 7, 11])
    np.testing.assert_allclose(result["CCC/USDT"].to_numpy(), [6, 9, 10])
    expected = [
        4.0,  # (1 + 5 + 6) / 3 = 12 / 3
        6.0,  # (2 + 7 + 9) / 3 = 18 / 3
        8.0,  # (3 + 11 + 10) / 3 = 24 / 3
    ]
    np.testing.assert_allclose(result["mean"].to_numpy(), expected)


def test_single_pair_mean_equals_that_pair():
    data = {"AAA/USDT": _frame([7, 8, 12])}

    result = combined_dataframes_with_rel_mean(data, FROMDT, TODT)

    # mean of one value is the value: 7/1, 8/1, 12/1
    np.testing.assert_allclose(result["mean"].to_numpy(), [7, 8, 12])


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combined_dataframes_with_rel_mean({}, FROMDT, TODT)


# LOOKS WRONG: the name says "rel_mean" but the docstring promises a column "mean" holding the plain mean of all pairs, where I would expect a documented relative-change definition or a name without "rel", because averaging raw prices lets high-priced pairs dominate.
# LOOKS WRONG: the signature requires fromdt and todt but the docstring has no :param entry for either, where I would expect their effect on the rows and on any relative baseline to be stated.

# NOT SETTLED: pairs may have missing candles on some dates; should "mean" then use only the available pairs, fill the gaps first, or be NaN?
# NOT SETTLED: a "relative" mean could be measured from the first row in the fromdt-todt window or from the previous row; is any such value meant to be returned, and against which reference point?
