# pandas is imported because the function's inputs and output are DataFrames.
import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import combine_dataframes_by_column


def _frame(close, open_=None):
    # The dates are both the index and the "date" column, so the expected row
    # labels are the same whichever of the two is used for alignment.
    dates = pd.date_range("2024-01-01", periods=len(close), freq="D", tz="UTC")
    if open_ is None:
        open_ = [value + 1000.0 for value in close]
    return pd.DataFrame(
        {"date": dates, "open": open_, "close": close},
        index=pd.DatetimeIndex(dates, name=None),
    )


def _dates(n):
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def test_single_pair_column_is_named_after_key():
    result = combine_dataframes_by_column({"BTC/USDT": _frame([10.0, 11.0, 12.0])})

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["BTC/USDT"]  # one key -> one column
    # close copied unchanged: [10, 11, 12]
    np.testing.assert_array_equal(result["BTC/USDT"].to_numpy(), [10.0, 11.0, 12.0])


def test_default_column_is_close():
    data = {
        "BTC/USDT": _frame([10.0, 11.0], open_=[1.0, 2.0]),
        "ETH/USDT": _frame([20.0, 21.0], open_=[3.0, 4.0]),
    }
    result = combine_dataframes_by_column(data)

    assert result.shape == (2, 2)  # 2 shared dates x 2 pairs
    assert set(result.columns) == {"BTC/USDT", "ETH/USDT"}
    # BTC close = [10, 11]
    np.testing.assert_array_equal(result["BTC/USDT"].to_numpy(), [10.0, 11.0])
    # ETH close = [20, 21]
    np.testing.assert_array_equal(result["ETH/USDT"].to_numpy(), [20.0, 21.0])


def test_requested_column_is_used():
    data = {
        "BTC/USDT": _frame([10.0, 11.0], open_=[1.0, 2.0]),
        "ETH/USDT": _frame([20.0, 21.0], open_=[3.0, 4.0]),
    }
    result = combine_dataframes_by_column(data, column="open")

    assert set(result.columns) == {"BTC/USDT", "ETH/USDT"}
    # BTC open = [1, 2]
    np.testing.assert_array_equal(result["BTC/USDT"].to_numpy(), [1.0, 2.0])
    # ETH open = [3, 4]
    np.testing.assert_array_equal(result["ETH/USDT"].to_numpy(), [3.0, 4.0])


def test_rows_keep_their_dates():
    data = {
        "BTC/USDT": _frame([10.0, 11.0, 12.0]),
        "ETH/USDT": _frame([20.0, 21.0, 22.0]),
    }
    result = combine_dataframes_by_column(data)

    # both inputs cover 2024-01-01 to 2024-01-03, so there are 3 rows
    assert len(result) == 3
    assert list(result.index) == list(_dates(3))


def test_values_are_not_rescaled():
    result = combine_dataframes_by_column(
        {"A/B": _frame([0.00000123, 0.00000246]), "C/D": _frame([50000.0, 25000.0])}
    )

    # raw prices: no normalisation, returns or cumulative operation is documented
    np.testing.assert_allclose(
        result["A/B"].to_numpy(), [0.00000123, 0.00000246], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        result["C/D"].to_numpy(), [50000.0, 25000.0], rtol=1e-12, atol=0
    )


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combine_dataframes_by_column({})


# LOOKS WRONG: the task refers to a documented equation and cited definitions, but the docstring has neither, so I would not treat these tests as checking any published formula.

# NOT SETTLED: pairs with different date ranges could keep all dates (with NaN gaps) or only shared dates; which is intended?
# NOT SETTLED: rows could be aligned on a "date" column or on the existing index; which should be used when the index does not hold the dates?
