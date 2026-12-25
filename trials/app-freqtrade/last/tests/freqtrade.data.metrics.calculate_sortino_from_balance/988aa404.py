import numpy as np
import pandas as pd
import pytest

from freqtrade.data.metrics import calculate_sortino_from_balance

# The documentation names the Sortino ratio but gives no formula, target return,
# sampling period or annualization. No numeric value is asserted here. The tests
# cover the return type and the documented column arguments.

# Several gains and several losses of different sizes, so that the downside
# part of the ratio is not empty or constant.
BALANCES = [1000.0, 1050.0, 1029.0, 1100.0, 1067.0, 1150.0, 1127.0, 1200.0]
OTHER_BALANCES = [1000.0, 960.0, 990.0, 930.0, 945.0, 880.0, 910.0, 850.0]


def make_history(balances, date_col="date", balance_col="total_quote"):
    return pd.DataFrame(
        {
            date_col: pd.date_range("2024-01-01", periods=len(balances), freq="D", tz="UTC"),
            balance_col: balances,
        }
    )


def test_returns_finite_float():
    result = calculate_sortino_from_balance(make_history(BALANCES))

    assert isinstance(result, float)
    assert np.isfinite(result)


def test_default_columns_are_date_and_total_quote():
    history = make_history(BALANCES)

    implicit = calculate_sortino_from_balance(history)
    explicit = calculate_sortino_from_balance(history, date_col="date", balance_col="total_quote")

    # Same data and same columns, so the two results must match.
    assert implicit == pytest.approx(explicit)


def test_custom_column_names_give_same_result_as_defaults():
    default = calculate_sortino_from_balance(make_history(BALANCES))
    custom = calculate_sortino_from_balance(
        make_history(BALANCES, date_col="timestamp", balance_col="equity"),
        date_col="timestamp",
        balance_col="equity",
    )

    # Only the column labels differ, so the result must be unchanged.
    assert custom == pytest.approx(default)


def test_balance_col_selects_the_requested_column():
    history = make_history(BALANCES)
    history["other_balance"] = OTHER_BALANCES

    result = calculate_sortino_from_balance(history, balance_col="other_balance")
    expected = calculate_sortino_from_balance(make_history(OTHER_BALANCES))

    # Must equal the ratio of OTHER_BALANCES alone, ignoring total_quote.
    assert result == pytest.approx(expected)


def test_additional_columns_do_not_change_result():
    history = make_history(BALANCES)
    expected = calculate_sortino_from_balance(history)
    history["unrelated"] = OTHER_BALANCES

    # The unrequested column is not part of the balance history being measured.
    assert calculate_sortino_from_balance(history) == pytest.approx(expected)


# NOT SETTLED: The Sortino formula is not given. What are the target or risk-free return, the downside deviation definition (which observations and denominator) and the annualization factor?
# NOT SETTLED: The return period is not defined. Are returns taken between consecutive snapshots or resampled (for example daily), and how are irregular snapshots, deposits and withdrawals treated?
