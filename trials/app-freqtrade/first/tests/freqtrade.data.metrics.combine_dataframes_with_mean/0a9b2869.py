import numpy as np
import pandas as pd  # needed only to build the DataFrame arguments the function requires
import pytest

from freqtrade.data.metrics import combine_dataframes_with_mean


def _frame(**columns):
    # Dates are supplied both as a "date" column and as the index, with identical values,
    # so the tests do not depend on which of the two is used to line up rows.
    length = len(next(iter(columns.values())))
    dates = pd.date_range("2024-01-01", periods=length, freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, **columns}, index=pd.DatetimeIndex(dates.values, tz="UTC"))


def _assert_values(result, name, expected):
    np.testing.assert_allclose(result[name].to_numpy(dtype=float), expected, rtol=1e-12)


def test_two_pairs_default_close_column():
    data = {
        "ETH/BTC": _frame(close=[1.0, 2.0, 3.0]),
        "LTC/BTC": _frame(close=[3.0, 6.0, 11.0]),
    }
    result = combine_dataframes_with_mean(data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3
    _assert_values(result, "ETH/BTC", [1.0, 2.0, 3.0])
    _assert_values(result, "LTC/BTC", [3.0, 6.0, 11.0])
    # (1+3)/2 = 2, (2+6)/2 = 4, (3+11)/2 = 7
    _assert_values(result, "mean", [2.0, 4.0, 7.0])


def test_three_pairs_is_arithmetic_mean_not_median():
    data = {
        "A/USDT": _frame(close=[1.0, 10.0]),
        "B/USDT": _frame(close=[2.0, 20.0]),
        "C/USDT": _frame(close=[9.0, 90.0]),
    }
    result = combine_dataframes_with_mean(data)

    # (1+2+9)/3 = 4, (10+20+90)/3 = 40
    _assert_values(result, "mean", [4.0, 40.0])


def test_single_pair_mean_equals_the_pair():
    result = combine_dataframes_with_mean({"ETH/BTC": _frame(close=[5.0, 7.5, 6.25])})

    _assert_values(result, "ETH/BTC", [5.0, 7.5, 6.25])
    # mean of one value is that value: 5/1, 7.5/1, 6.25/1
    _assert_values(result, "mean", [5.0, 7.5, 6.25])


def test_custom_column_is_used():
    data = {
        "A/USDT": _frame(close=[100.0, 200.0], open=[1.0, 4.0]),
        "B/USDT": _frame(close=[300.0, 400.0], open=[2.0, 8.0]),
    }
    result = combine_dataframes_with_mean(data, column="open")

    _assert_values(result, "A/USDT", [1.0, 4.0])
    _assert_values(result, "B/USDT", [2.0, 8.0])
    # (1+2)/2 = 1.5, (4+8)/2 = 6
    _assert_values(result, "mean", [1.5, 6.0])


def test_output_holds_pair_columns_and_mean_only():
    data = {
        "A/USDT": _frame(close=[1.0], volume=[50.0]),
        "B/USDT": _frame(close=[2.0], volume=[60.0]),
    }
    result = combine_dataframes_with_mean(data)

    # A retained "date" column is tolerated, since the documentation does not mention it
    assert set(result.columns) - {"date"} == {"A/USDT", "B/USDT", "mean"}


def test_input_frames_are_not_renamed():
    frame = _frame(close=[1.0, 2.0])
    combine_dataframes_with_mean({"A/USDT": frame})

    assert list(frame.columns) == ["date", "close"]
    # original values remain 1 and 2
    np.testing.assert_allclose(frame["close"].to_numpy(), [1.0, 2.0])


def test_no_data_raises_value_error():
    with pytest.raises(ValueError):
        combine_dataframes_with_mean({})


# NOT SETTLED: pairs with different date ranges or NaN prices could give a mean over the available pairs, NaN, or dropped rows; which should happen?
# NOT SETTLED: the documentation does not say whether rows are matched by a "date" column or by the DataFrame index; which key should align the pairs?
