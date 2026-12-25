import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_underwater


def _day(n):
    return pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=n - 1)


def _trades(values, value_col="profit_ratio", date_col="close_date"):
    return pd.DataFrame(
        {
            date_col: [_day(i) for i in range(1, len(values) + 1)],
            value_col: values,
        }
    )


def _check(result, drawdown, high_day, low_day, high_value, low_value):
    assert isinstance(result, tuple)
    assert len(result) == 5
    actual_drawdown, highdate, lowdate, highvalue, lowvalue = result
    assert abs(actual_drawdown) == pytest.approx(drawdown)
    assert pd.Timestamp(highdate) == _day(high_day)
    assert pd.Timestamp(lowdate) == _day(low_day)
    assert highvalue == pytest.approx(high_value)
    assert lowvalue == pytest.approx(low_value)


def test_default_columns_single_drawdown():
    trades = _trades([0.10, 0.20, -0.05, -0.10, 0.04])
    # cumulative: 0.10, 0.30, 0.25, 0.15, 0.19
    _check(
        calculate_underwater(trades),
        drawdown=0.15,  # 0.30 - 0.15
        high_day=2,
        low_day=4,
        high_value=0.30,  # 0.10 + 0.20
        low_value=0.15,  # 0.30 - 0.05 - 0.10
    )


def test_drawdown_value_is_float():
    result = calculate_underwater(_trades([0.10, -0.05, 0.02]))
    # cumulative: 0.10, 0.05, 0.07; drawdown: 0.10 - 0.05 = 0.05
    assert isinstance(result[0], (float, np.floating))
    assert abs(result[0]) == pytest.approx(0.05)


def test_largest_of_several_drawdowns_with_custom_value_column():
    trades = _trades([10.0, -4.0, 8.0, -3.0, -9.0, 2.0, 30.0], value_col="profit_abs")
    # cumulative: 10, 6, 14, 11, 2, 4, 34
    # drawdowns: 10 - 6 = 4; 14 - 2 = 12
    _check(
        calculate_underwater(trades, value_col="profit_abs"),
        drawdown=12.0,  # 14 - 2
        high_day=3,
        low_day=5,
        high_value=14.0,  # 10 - 4 + 8, not the later overall maximum of 34
        low_value=2.0,  # 14 - 3 - 9
    )


def test_interrupted_decline_counts_from_peak_to_deepest_trough():
    trades = _trades([5.0, -3.0, 1.0, -4.0, 10.0], value_col="profit_abs")
    # cumulative: 5, 2, 3, -1, 9
    _check(
        calculate_underwater(trades, value_col="profit_abs"),
        drawdown=6.0,  # 5 - (-1)
        high_day=1,
        low_day=4,
        high_value=5.0,  # first trade
        low_value=-1.0,  # 5 - 3 + 1 - 4
    )


def test_custom_date_column():
    trades = _trades([3.0, 4.0, -5.0, 1.0], value_col="profit_abs", date_col="exit_time")
    # cumulative: 3, 7, 2, 3
    _check(
        calculate_underwater(trades, date_col="exit_time", value_col="profit_abs"),
        drawdown=5.0,  # 7 - 2
        high_day=2,
        low_day=3,
        high_value=7.0,  # 3 + 4
        low_value=2.0,  # 7 - 5
    )


def test_unsorted_trades_are_evaluated_in_close_date_order():
    trades = _trades([10.0, -4.0, 8.0, -3.0, -9.0, 2.0, 30.0], value_col="profit_abs")
    shuffled = trades.iloc[[6, 2, 4, 0, 5, 1, 3]].reset_index(drop=True)
    # chronological cumulative: 10, 6, 14, 11, 2, 4, 34
    _check(
        calculate_underwater(shuffled, value_col="profit_abs"),
        drawdown=12.0,  # 14 - 2
        high_day=3,
        low_day=5,
        high_value=14.0,  # 10 - 4 + 8
        low_value=2.0,  # 14 - 3 - 9
    )


def test_absolute_drawdown_unaffected_by_starting_balance():
    trades = _trades([100.0, -30.0, -20.0, 10.0], value_col="profit_abs")
    result = calculate_underwater(trades, value_col="profit_abs", starting_balance=1000.0)
    # balance: 1100, 1070, 1050, 1060; drawdown: 1100 - 1050 = 50
    assert abs(result[0]) == pytest.approx(50.0)
    assert pd.Timestamp(result[1]) == _day(1)
    assert pd.Timestamp(result[2]) == _day(3)


def test_empty_trades_raise_value_error():
    trades = pd.DataFrame(
        {
            "close_date": pd.Series(dtype="datetime64[ns, UTC]"),
            "profit_ratio": pd.Series(dtype="float64"),
        }
    )
    with pytest.raises(ValueError):
        calculate_underwater(trades)


# LOOKS WRONG: the function is named calculate_underwater but documented as returning only the max drawdown tuple; I would expect an underwater (drawdown over time) series, since that is what the term means, so the docstring may belong to a max drawdown function.
# LOOKS WRONG: value_col defaults to profit_ratio while the result is called an absolute drawdown; I would expect an amount column, since summed per-trade ratios do not give an account-level drawdown when stake sizes differ.

# NOT SETTLED: the sign of the returned drawdown is not given (the tests compare its magnitude only); should a decline be returned as a positive or a negative number?
# NOT SETTLED: the reference point of the cumulative curve is not given; do highvalue and lowvalue include starting_balance, and does the balance before the first trade count as a peak when the first trade is a loss?
