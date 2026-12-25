import numpy as np
import pandas as pd  # required only to build the DataFrame input
import pytest

from freqtrade.data.metrics import calculate_underwater

# Definitions used:
#   cumulative_i = sum of values up to trade i, ordered by date
#   high_i       = running maximum of cumulative
#   drawdown_i   = cumulative_i - high_i
#   max drawdown = the drawdown of largest magnitude
# The first trade is a gain in every case, so the peak is a traded value.

# values:     0.5,  0.25, -0.25, -0.125, 0.25
# cumulative: 0.5,  0.75,  0.5,   0.375, 0.625
# high:       0.5,  0.75,  0.75,  0.75,  0.75
# drawdown:   0.0,  0.0,  -0.25, -0.375, -0.125
VALUES = [0.5, 0.25, -0.25, -0.125, 0.25]


def make_trades(values, date_col="close_date", value_col="profit_ratio"):
    dates = pd.date_range("2020-01-01", periods=len(values), freq="D", tz="UTC")
    return pd.DataFrame({date_col: dates, value_col: values})


def day(n):
    return pd.Timestamp(f"2020-01-{n:02d}", tz="UTC")


def test_returns_documented_five_element_tuple():
    result = calculate_underwater(make_trades(VALUES))
    assert isinstance(result, tuple)
    assert len(result) == 5  # (drawdown, highdate, lowdate, highvalue, lowvalue)


def test_max_drawdown_magnitude():
    result = calculate_underwater(make_trades(VALUES))
    # 0.75 - 0.375 = 0.375
    assert np.isclose(abs(result[0]), 0.375)


def test_high_and_low_dates():
    result = calculate_underwater(make_trades(VALUES))
    assert pd.Timestamp(result[1]) == day(2)  # cumulative peak 0.75
    assert pd.Timestamp(result[2]) == day(4)  # cumulative trough 0.375


def test_high_and_low_values():
    result = calculate_underwater(make_trades(VALUES))
    assert np.isclose(result[3], 0.75)  # 0.5 + 0.25
    assert np.isclose(result[4], 0.375)  # 0.75 - 0.25 - 0.125


def test_unsorted_input_is_evaluated_in_date_order():
    trades = make_trades(VALUES).iloc[[3, 0, 4, 2, 1]]
    result = calculate_underwater(trades)
    assert np.isclose(abs(result[0]), 0.375)  # 0.75 - 0.375
    assert pd.Timestamp(result[1]) == day(2)
    assert pd.Timestamp(result[2]) == day(4)


def test_custom_column_names():
    trades = make_trades(VALUES, date_col="when", value_col="profit_abs")
    result = calculate_underwater(trades, date_col="when", value_col="profit_abs")
    assert np.isclose(abs(result[0]), 0.375)  # 0.75 - 0.375
    assert pd.Timestamp(result[1]) == day(2)
    assert pd.Timestamp(result[2]) == day(4)


def test_later_larger_drawdown_is_selected():
    # values:     1.0, -0.25, 1.0,  -0.75, -0.25
    # cumulative: 1.0,  0.75, 1.75,  1.0,   0.75
    # drawdown:   0.0, -0.25, 0.0,  -0.75, -1.0
    result = calculate_underwater(make_trades([1.0, -0.25, 1.0, -0.75, -0.25]))
    assert np.isclose(abs(result[0]), 1.0)  # 1.75 - 0.75
    assert pd.Timestamp(result[1]) == day(3)
    assert pd.Timestamp(result[2]) == day(5)
    assert np.isclose(result[3], 1.75)  # 1.0 - 0.25 + 1.0
    assert np.isclose(result[4], 0.75)  # 1.75 - 0.75 - 0.25


def test_starting_balance_does_not_change_absolute_drawdown():
    result = calculate_underwater(make_trades(VALUES), starting_balance=100.0)
    # (100 + 0.75) - (100 + 0.375) = 0.375
    assert np.isclose(abs(result[0]), 0.375)
    assert pd.Timestamp(result[1]) == day(2)
    assert pd.Timestamp(result[2]) == day(4)


def test_empty_dataframe_raises_value_error():
    with pytest.raises(ValueError):
        calculate_underwater(make_trades([]))


# LOOKS WRONG: the documented return is one max drawdown with its high and low, I would expect a per-trade drawdown series, because the function is named "underwater" (as in an underwater plot).
# LOOKS WRONG: the docstring says columns close_date and profit_ratio are required, I would expect the columns named by date_col and value_col, because both are configurable.

# NOT SETTLED: sign of the drawdown; should "absolute max drawdown" be returned as a positive magnitude or a negative change?
# NOT SETTLED: effect of starting_balance, which is undocumented; should highvalue and lowvalue include it, and does the starting point count as a peak if the first trade loses?
