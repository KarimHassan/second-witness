import numpy as np
import pandas as pd  # needed only because the function takes a DataFrame
import pytest

from freqtrade.data.metrics import calculate_max_drawdown_from_balance


def _dates(n):
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def _frame(values, date_col="date", balance_col="total_quote"):
    return pd.DataFrame({date_col: _dates(len(values)), balance_col: values})


def _check(result, values, high_idx, low_idx, abs_dd, rel_dd):
    dates = _dates(len(values))
    assert result.drawdown_abs == pytest.approx(abs_dd)
    assert result.relative_account_drawdown == pytest.approx(rel_dd)
    assert result.high_date == dates[high_idx]
    assert result.low_date == dates[low_idx]
    # Holds whether high/low are raw balances or changes from the start
    assert result.high_value - result.low_value == pytest.approx(abs_dd)


@pytest.mark.parametrize("relative", [False, True])
def test_basic_peak_to_trough(relative):
    values = [100.0, 120.0, 90.0, 110.0, 80.0, 130.0]
    result = calculate_max_drawdown_from_balance(_frame(values), relative=relative)
    # running peak: 100, 120, 120, 120, 120, 130
    # drawdowns:      0,   0,  30,  10,  40,   0
    # maximum = 120 - 80 = 40; relative = 40 / 120 = 1/3
    _check(result, values, 1, 4, 40.0, 40.0 / 120.0)


def test_first_snapshot_is_the_peak():
    values = [1000.0, 900.0, 750.0, 800.0]
    result = calculate_max_drawdown_from_balance(_frame(values))
    # 1000 - 750 = 250; 250 / 1000 = 0.25
    _check(result, values, 0, 2, 250.0, 0.25)


def test_absolute_mode_selects_largest_amount():
    values = [100.0, 50.0, 200.0, 130.0]
    result = calculate_max_drawdown_from_balance(_frame(values), relative=False)
    # first fall: 100 - 50 = 50 (50 / 100 = 0.50)
    # second fall: 200 - 130 = 70 (70 / 200 = 0.35); 70 > 50
    _check(result, values, 2, 3, 70.0, 0.35)


def test_relative_mode_selects_largest_fraction():
    values = [100.0, 50.0, 200.0, 130.0]
    result = calculate_max_drawdown_from_balance(_frame(values), relative=True)
    # first fall: 50 / 100 = 0.50 (amount 50)
    # second fall: 70 / 200 = 0.35; 0.50 > 0.35
    _check(result, values, 0, 1, 50.0, 0.50)


def test_trough_before_global_peak_is_not_paired_with_it():
    values = [100.0, 60.0, 300.0, 280.0]
    result = calculate_max_drawdown_from_balance(_frame(values))
    # 100 - 60 = 40; 300 - 280 = 20; the later peak cannot precede the 60
    # 40 / 100 = 0.40
    _check(result, values, 0, 1, 40.0, 0.40)


def test_custom_column_names():
    values = [200.0, 250.0, 175.0, 225.0]
    frame = _frame(values, date_col="when", balance_col="equity")
    result = calculate_max_drawdown_from_balance(frame, date_col="when", balance_col="equity")
    # 250 - 175 = 75; 75 / 250 = 0.30
    _check(result, values, 1, 2, 75.0, 0.30)


def test_unrelated_columns_are_ignored():
    values = [100.0, 150.0, 120.0]
    frame = _frame(values)
    frame["other"] = [999.0, 1.0, 500.0]
    result = calculate_max_drawdown_from_balance(frame)
    # 150 - 120 = 30; 30 / 150 = 0.20
    _check(result, values, 1, 2, 30.0, 0.20)


@pytest.mark.parametrize("scale", [0.001, 1000.0])
def test_scaling_balances(scale):
    values = np.array([100.0, 120.0, 90.0, 110.0]) * scale
    result = calculate_max_drawdown_from_balance(_frame(values))
    # amount = (120 - 90) * scale = 30 * scale; fraction = 30 / 120 = 0.25
    _check(result, values, 1, 2, 30.0 * scale, 0.25)


def test_empty_frame_raises_value_error():
    frame = pd.DataFrame({"date": [], "total_quote": []})
    with pytest.raises(ValueError):
        calculate_max_drawdown_from_balance(frame)


# NOT SETTLED: the reference point of high_value and low_value; should they be raw balances or changes from the first snapshot?
# NOT SETTLED: the handling of rows not in date order; should the function sort by date_col or use the rows as supplied?
