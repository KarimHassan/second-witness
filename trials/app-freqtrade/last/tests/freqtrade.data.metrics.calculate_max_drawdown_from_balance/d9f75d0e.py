import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_max_drawdown_from_balance


def _dates(n):
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def _frame(values, date_col="date", balance_col="total_quote"):
    return pd.DataFrame(
        {date_col: _dates(len(values)), balance_col: np.array(values, dtype=float)}
    )


def _assert_period(result, values_len, high_idx, low_idx):
    dates = _dates(values_len)
    assert pd.Timestamp(result.high_date) == dates[high_idx]
    assert pd.Timestamp(result.low_date) == dates[low_idx]


def _assert_ratio(actual, fraction):
    # The unit (fraction or percent) is not documented, so either is accepted.
    assert actual == pytest.approx(fraction) or actual == pytest.approx(fraction * 100)


# Drops: 100 -> 50 is 50 absolute, 50 / 100 = 0.50 relative
#        200 -> 130 is 70 absolute, 70 / 200 = 0.35 relative
TWO_DROPS = [100, 50, 80, 200, 130, 180]


def test_default_selects_largest_absolute_drawdown():
    result = calculate_max_drawdown_from_balance(_frame(TWO_DROPS))

    assert abs(result.drawdown_abs) == pytest.approx(70)  # 200 - 130 = 70
    _assert_ratio(abs(result.relative_account_drawdown), 0.35)  # 70 / 200
    _assert_period(result, len(TWO_DROPS), 3, 4)


def test_relative_selects_largest_relative_drawdown():
    result = calculate_max_drawdown_from_balance(_frame(TWO_DROPS), relative=True)

    assert abs(result.drawdown_abs) == pytest.approx(50)  # 100 - 50 = 50
    _assert_ratio(abs(result.relative_account_drawdown), 0.5)  # 50 / 100
    _assert_period(result, len(TWO_DROPS), 0, 1)


@pytest.mark.parametrize("relative", [False, True])
def test_trough_must_follow_peak(relative):
    values = [60, 100, 90, 150]
    result = calculate_max_drawdown_from_balance(_frame(values), relative=relative)

    assert abs(result.drawdown_abs) == pytest.approx(10)  # 100 - 90 = 10
    _assert_ratio(abs(result.relative_account_drawdown), 0.1)  # 10 / 100
    _assert_period(result, len(values), 1, 2)


@pytest.mark.parametrize("relative", [False, True])
def test_drawdown_spans_intermediate_recovery(relative):
    values = [100, 200, 150, 170, 120, 210]
    result = calculate_max_drawdown_from_balance(_frame(values), relative=relative)

    assert abs(result.drawdown_abs) == pytest.approx(80)  # 200 - 120 = 80
    _assert_ratio(abs(result.relative_account_drawdown), 0.4)  # 80 / 200
    _assert_period(result, len(values), 1, 4)


def test_drawdown_ending_at_last_snapshot():
    values = [100, 120, 110, 90]
    result = calculate_max_drawdown_from_balance(_frame(values))

    assert abs(result.drawdown_abs) == pytest.approx(30)  # 120 - 90 = 30
    _assert_ratio(abs(result.relative_account_drawdown), 0.25)  # 30 / 120
    _assert_period(result, len(values), 1, 3)


def test_custom_column_names():
    frame = _frame(TWO_DROPS, date_col="snapshot_time", balance_col="equity")
    result = calculate_max_drawdown_from_balance(
        frame, date_col="snapshot_time", balance_col="equity"
    )

    assert abs(result.drawdown_abs) == pytest.approx(70)  # 200 - 130 = 70
    _assert_period(result, len(TWO_DROPS), 3, 4)


def test_rows_are_evaluated_in_time_order():
    frame = _frame(TWO_DROPS).iloc[[4, 0, 5, 2, 1, 3]].reset_index(drop=True)
    result = calculate_max_drawdown_from_balance(frame)

    assert abs(result.drawdown_abs) == pytest.approx(70)  # 200 - 130 = 70
    _assert_period(result, len(TWO_DROPS), 3, 4)


def test_empty_balance_history_raises_value_error():
    frame = pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
            "total_quote": pd.Series(dtype=float),
        }
    )
    with pytest.raises(ValueError):
        calculate_max_drawdown_from_balance(frame)


# NOT SETTLED: the unit and sign of the drawdown figures are not stated. Should they be positive or negative, and is the relative figure a fraction or a percentage?
# NOT SETTLED: the contents of high_value and low_value are not stated. Are they the raw balances at the peak and trough, or changes from the first balance?
