import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import combine_dataframes_with_mean


def _frame(**columns):
    length = len(next(iter(columns.values())))
    dates = pd.date_range("2024-01-01", periods=length, freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, **columns})


def _data():
    return {
        "BTC/USDT": _frame(close=[10.0, 20.0, 30.0], open=[1.0, 2.0, 3.0]),
        "ETH/USDT": _frame(close=[2.0, 4.0, 9.0], open=[5.0, 8.0, 13.0]),
        "XRP/USDT": _frame(close=[3.0, 6.0, 3.0], open=[9.0, 2.0, 2.0]),
    }


def test_returns_dataframe_with_pair_columns_and_mean():
    result = combine_dataframes_with_mean(_data())

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"BTC/USDT", "ETH/USDT", "XRP/USDT", "mean"}
    assert len(result) == 3


def test_default_column_is_close():
    result = combine_dataframes_with_mean(_data())

    np.testing.assert_allclose(result["BTC/USDT"].to_numpy(), [10.0, 20.0, 30.0])
    np.testing.assert_allclose(result["ETH/USDT"].to_numpy(), [2.0, 4.0, 9.0])
    np.testing.assert_allclose(result["XRP/USDT"].to_numpy(), [3.0, 6.0, 3.0])


def test_mean_is_row_wise_mean_of_all_pairs():
    result = combine_dataframes_with_mean(_data())

    # (10+2+3)/3 = 5; (20+4+6)/3 = 10; (30+9+3)/3 = 14
    np.testing.assert_allclose(result["mean"].to_numpy(), [5.0, 10.0, 14.0])


def test_explicit_column_is_used():
    result = combine_dataframes_with_mean(_data(), column="open")

    np.testing.assert_allclose(result["BTC/USDT"].to_numpy(), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(result["ETH/USDT"].to_numpy(), [5.0, 8.0, 13.0])
    np.testing.assert_allclose(result["XRP/USDT"].to_numpy(), [9.0, 2.0, 2.0])
    # (1+5+9)/3 = 5; (2+8+2)/3 = 4; (3+13+2)/3 = 6
    np.testing.assert_allclose(result["mean"].to_numpy(), [5.0, 4.0, 6.0])


def test_single_pair_mean_equals_that_pair():
    data = {"BTC/USDT": _frame(close=[7.0, 8.5, 6.0])}

    result = combine_dataframes_with_mean(data)

    assert set(result.columns) == {"BTC/USDT", "mean"}
    np.testing.assert_allclose(result["BTC/USDT"].to_numpy(), [7.0, 8.5, 6.0])
    # mean of one value is the value itself: 7/1, 8.5/1, 6/1
    np.testing.assert_allclose(result["mean"].to_numpy(), [7.0, 8.5, 6.0])


def test_negative_and_fractional_values():
    data = {
        "A/B": _frame(value=[-1.5, 0.25]),
        "C/D": _frame(value=[0.5, 0.5]),
    }

    result = combine_dataframes_with_mean(data, column="value")

    # (-1.5+0.5)/2 = -0.5; (0.25+0.5)/2 = 0.375
    np.testing.assert_allclose(result["mean"].to_numpy(), [-0.5, 0.375])


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combine_dataframes_with_mean({})


# NOT SETTLED: how rows are matched across pairs, and whether unmatched timestamps are kept, is not stated; should frames be aligned by a date column, the index or position, using the union or intersection?
# NOT SETTLED: the mean for a row where some pair has no value is not defined; should it average the available pairs or be NaN?
